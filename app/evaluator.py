import argparse
import json
import re
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

import litellm
import yaml
from dotenv import load_dotenv
from openai import APIError as ProviderAPIError
from pydantic import ValidationError

from app.models_config import (
    PROJECT_ROOT,
    ModelsConfig,
    ProviderConfig,
    load_models_config,
    provider_api_key,
)
from app.resilience import sanitized_provider_error_code

CompletionAdapter = Callable[..., Any]
Clock = Callable[[], float]
_PROVIDER_EXCEPTIONS = (
    ProviderAPIError,
    litellm.exceptions.APIError,
    OSError,
    RuntimeError,
    TimeoutError,
    ConnectionError,
)


def _completion_model(provider: ProviderConfig) -> str:
    if provider.provider == "ollama":
        return f"ollama_chat/{provider.model}"
    return f"{provider.provider}/{provider.model}"


def _response_content(response: Any) -> str:
    if hasattr(response, "model_dump"):
        response = response.model_dump(exclude_none=True)
    if not isinstance(response, dict):
        raise TypeError("Provider response is not an object.")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise TypeError("Provider response has no choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise TypeError("Provider response has no text content.")
    return message["content"]


def _run_check(
    adapter: CompletionAdapter,
    provider: ProviderConfig,
    prompt: str,
    *,
    max_tokens: int,
    clock: Clock,
    response_format: dict[str, str] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    started_at = clock()
    options: dict[str, Any] = {
        "model": _completion_model(provider),
        "messages": [{"role": "user", "content": prompt}],
        "api_base": provider.base_url,
        "max_tokens": min(max_tokens, provider.max_tokens_per_request),
        "temperature": 0,
    }
    api_key = provider_api_key(provider)
    if api_key is not None:
        options["api_key"] = api_key
    if response_format is not None:
        options["response_format"] = response_format

    try:
        content = _response_content(adapter(**options))
    except _PROVIDER_EXCEPTIONS as exc:
        return None, {
            "passed": False,
            "latency_ms": max(0, round((clock() - started_at) * 1000)),
            "error_code": sanitized_provider_error_code(exc),
        }
    except (TypeError, ValueError):
        return None, {
            "passed": False,
            "latency_ms": max(0, round((clock() - started_at) * 1000)),
            "error_code": "invalid_response",
        }

    return content, {
        "passed": bool(content.strip()),
        "latency_ms": max(0, round((clock() - started_at) * 1000)),
    }


def evaluate_provider(
    provider_name: str,
    config: ModelsConfig,
    *,
    completion_adapter: CompletionAdapter = litellm.completion,
    clock: Clock = perf_counter,
) -> dict[str, Any]:
    provider = config.providers.get(provider_name)
    if provider is None:
        raise ValueError("The requested provider is not configured.")

    connection_content, connection_check = _run_check(
        completion_adapter,
        provider,
        "Reply with the single word PONG.",
        max_tokens=16,
        clock=clock,
    )
    connection_check["passed"] = (
        connection_check["passed"] and connection_content is not None
    )

    json_content, json_check = _run_check(
        completion_adapter,
        provider,
        'Return a JSON object with exactly these fields: {"ok": true, "value": 1}.',
        max_tokens=128,
        clock=clock,
        response_format={"type": "json_object"},
    )
    valid_json = False
    if json_content is not None:
        try:
            parsed_json = json.loads(json_content)
        except json.JSONDecodeError:
            parsed_json = None
        valid_json = (
            isinstance(parsed_json, dict)
            and set(parsed_json) == {"ok", "value"}
            and parsed_json.get("ok") is True
            and parsed_json.get("value") == 1
        )
    json_check["valid_json"] = valid_json
    json_check["passed"] = json_check["passed"] and valid_json
    if json_content is not None:
        json_check.pop("error_code", None)

    code_content, code_check = _run_check(
        completion_adapter,
        provider,
        "Write a simple Python function named add that returns the sum of two integers. Return code only; do not run it.",
        max_tokens=256,
        clock=clock,
    )
    generated_code = bool(
        code_content is not None
        and re.search(r"(?m)^\s*def\s+add\s*\(", code_content) is not None
    )
    code_check["generated_code"] = generated_code
    code_check["executed"] = False
    code_check["passed"] = code_check["passed"] and generated_code
    if code_content is not None:
        code_check.pop("error_code", None)

    checks = {
        "connectivity_auth": connection_check,
        "json_contract": json_check,
        "code_generation": code_check,
    }
    return {
        "provider": provider_name,
        "model": provider.model,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "last_validated": (
            provider.last_validated.isoformat()
            if provider.last_validated is not None
            else None
        ),
        "configured_limits": {
            "rpm_limit": provider.rpm_limit,
            "rpd_limit": provider.rpd_limit,
            "max_tokens_per_request": provider.max_tokens_per_request,
        },
        "privacy_policy_approved": provider.privacy_policy_approved,
        "human_approval_required": True,
        "checks": checks,
        "overall_passed": all(check["passed"] for check in checks.values()),
    }


def _print_human_report(report: dict[str, Any]) -> None:
    print(f"Provider: {report['provider']} ({report['model']})")
    for name, result in report["checks"].items():
        status_text = "PASS" if result["passed"] else "FAIL"
        print(f"{name}: {status_text} ({result['latency_ms']} ms)")
    print(f"Overall: {'PASS' if report['overall_passed'] else 'FAIL'}")
    print("Human approval required; generated code was not executed.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a configured provider without executing generated code."
    )
    parser.add_argument("provider", help="Provider key from config/models.yaml")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the evaluation report as JSON.",
    )
    args = parser.parse_args(argv)
    load_dotenv(PROJECT_ROOT / ".env")
    litellm.turn_off_message_logging = True
    litellm.set_verbose = False

    try:
        config = load_models_config()
        report = evaluate_provider(args.provider, config)
    except (OSError, ValueError, ValidationError, yaml.YAMLError):
        print("Provider evaluation could not be completed.", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human_report(report)
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
