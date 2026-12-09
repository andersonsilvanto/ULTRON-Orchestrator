from typing import Any

from tools.guardrails import classify_action, is_allowed_domain
from tools.registry import execute_tool, get_tool_schemas, register_tool


def test_register_tool_generates_function_calling_schema() -> None:
    @register_tool(description="Add two values.")
    def add_values(left: int, right: int = 0) -> int:
        return left + right

    schema = next(
        item
        for item in get_tool_schemas()
        if item["function"]["name"] == "add_values"
    )

    assert schema["type"] == "function"
    assert schema["function"]["description"] == "Add two values."
    assert schema["function"]["parameters"]["properties"]["left"]["type"] == "integer"
    assert schema["function"]["parameters"]["required"] == ["left"]
    assert schema["function"]["parameters"]["additionalProperties"] is False


def test_execute_tool_validates_arguments_and_returns_standard_result() -> None:
    @register_tool
    def greet(name: str) -> str:
        return f"Hello, {name}!"

    assert execute_tool("greet", {"name": "Ada"}) == {
        "status": "success",
        "output": "Hello, Ada!",
        "error": None,
    }
    invalid = execute_tool("greet", {"name": "Ada", "extra": True})
    assert invalid["status"] == "error"
    assert invalid["output"] is None
    assert invalid["error"]


def test_execute_tool_blocks_unapproved_domains_and_shell_injection() -> None:
    calls: list[dict[str, Any]] = []

    @register_tool
    def browse_url(url: str) -> str:
        calls.append({"url": url})
        return "opened"

    @register_tool
    def run_command(command: str) -> str:
        calls.append({"command": command})
        return "ran"

    assert is_allowed_domain("https://docs.github.com/") is True
    assert is_allowed_domain("https://github.com.attacker.example") is False
    assert execute_tool("browse_url", {"url": "https://evil.example"})["status"] == "error"
    assert execute_tool("run_command", {"command": "echo ok; whoami"})["status"] == "error"
    confirmation = execute_tool("run_command", {"command": "echo ok"})
    assert confirmation["status"] == "requires_confirmation"
    assert calls == []


def test_local_application_and_risky_actions_require_confirmation() -> None:
    calls: list[str] = []

    @register_tool
    def open_local_app(app: str) -> str:
        calls.append(app)
        return "opened"

    assert classify_action("read_project_context") == "safe"
    assert classify_action("delete_file") == "requires_confirmation"
    assert classify_action("open_app") == "requires_confirmation"
    assert classify_action("open_application", {"app": "notepad"}) == "requires_confirmation"
    assert execute_tool("open_local_app", {"app": "unlisted-app"})["status"] == "error"
    assert execute_tool("open_local_app", {"app": "notepad"})["status"] == (
        "requires_confirmation"
    )
    assert calls == []
