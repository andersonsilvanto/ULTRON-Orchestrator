import copy
import inspect
from collections.abc import Callable
from typing import Any, TypeVar, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from tools.guardrails import (
    Classification,
    GuardrailViolation,
    classify_action,
    validate_arguments,
)

ToolFunction = TypeVar("ToolFunction", bound=Callable[..., Any])


class _RegisteredTool:
    def __init__(
        self,
        function: Callable[..., Any],
        argument_model: type[BaseModel],
        description: str,
        safety: Classification,
    ) -> None:
        self.function = function
        self.argument_model = argument_model
        self.safety = safety
        self.schema = {
            "type": "function",
            "function": {
                "name": function.__name__,
                "description": description,
                "parameters": argument_model.model_json_schema(),
            },
        }


_TOOL_REGISTRY: dict[str, _RegisteredTool] = {}


def _argument_model(function: Callable[..., Any]) -> type[BaseModel]:
    signature = inspect.signature(function)
    hints = get_type_hints(function, include_extras=True)
    fields: dict[str, tuple[Any, Any]] = {}

    for name, parameter in signature.parameters.items():
        if parameter.kind in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            raise TypeError("Tool functions cannot use *args or **kwargs.")
        if name not in hints:
            raise TypeError(f"Tool parameter {name!r} must have a type annotation.")
        default = (
            parameter.default
            if parameter.default is not inspect.Parameter.empty
            else ...
        )
        fields[name] = (hints[name], default)

    return create_model(
        f"{function.__name__.title().replace('_', '')}Arguments",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


@overload
def register_tool(
    function: ToolFunction,
    *,
    description: str | None = None,
    safety: Classification = "safe",
) -> ToolFunction: ...


@overload
def register_tool(
    function: None = None,
    *,
    description: str | None = None,
    safety: Classification = "safe",
) -> Callable[[ToolFunction], ToolFunction]: ...


def register_tool(
    function: ToolFunction | None = None,
    *,
    description: str | None = None,
    safety: Classification = "safe",
) -> ToolFunction | Callable[[ToolFunction], ToolFunction]:
    """Register a typed Python function and expose its OpenAI-style tool schema."""
    if safety not in {"safe", "requires_confirmation"}:
        raise ValueError("Tool safety must be 'safe' or 'requires_confirmation'.")

    def decorate(tool_function: ToolFunction) -> ToolFunction:
        name = tool_function.__name__
        if name in _TOOL_REGISTRY:
            raise ValueError(f"A tool named {name!r} is already registered.")
        tool_description = description or inspect.getdoc(tool_function) or name
        _TOOL_REGISTRY[name] = _RegisteredTool(
            tool_function,
            _argument_model(tool_function),
            tool_description,
            safety,
        )
        return tool_function

    if function is not None:
        return decorate(function)
    return decorate


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return JSON schemas in the standard function-calling ``tools`` format."""
    return [copy.deepcopy(tool.schema) for tool in _TOOL_REGISTRY.values()]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate and execute a registered tool, returning a uniform result."""
    tool = _TOOL_REGISTRY.get(name)
    if tool is None:
        return {
            "status": "error",
            "output": None,
            "error": f"Unknown tool: {name}",
        }
    try:
        parsed_arguments = tool.argument_model.model_validate(arguments)
        validated = parsed_arguments.model_dump(mode="python")
        validate_arguments(validated)
        classification = classify_action(
            name,
            validated,
            safety=tool.safety,
        )
        if classification == "requires_confirmation":
            return {
                "status": classification,
                "output": None,
                "error": "Human confirmation is required before executing this tool.",
            }
        output = tool.function(**validated)
    except (ValidationError, GuardrailViolation) as exc:
        return {"status": "error", "output": None, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - tool errors are part of the result contract
        return {
            "status": "error",
            "output": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"status": "success", "output": output, "error": None}
