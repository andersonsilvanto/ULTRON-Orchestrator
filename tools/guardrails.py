import re
from collections.abc import Mapping
from typing import Literal
from urllib.parse import urlsplit

from tools.skills_config import load_skills_config

Classification = Literal["safe", "requires_confirmation"]

_SKILLS_CONFIG = load_skills_config()
ALLOWED_WEB_DOMAINS = _SKILLS_CONFIG["allowed_web_domains"]
ALLOWED_LOCAL_APPS = frozenset(_SKILLS_CONFIG["applications"])

_SHELL_INJECTION_CHARACTERS = re.compile(r"[;&|`$<>^()!%\r\n]")
_SHELL_ARGUMENT_NAMES = frozenset({"cmd", "command", "script", "shell"})
_URL_ARGUMENT_NAMES = frozenset({"domain", "url", "website"})
_APP_ARGUMENT_NAMES = frozenset({"app", "app_alias", "application"})
_CONFIRMATION_TOKENS = frozenset(
    {
        "delete",
        "execute",
        "install",
        "launch",
        "modify",
        "open_app",
        "purchase",
        "remove",
        "send",
        "submit",
        "update",
        "write",
    }
)


class GuardrailViolation(ValueError):
    """Raised when a tool request violates a configured safety policy."""


def _normalized_domain(value: str) -> str:
    candidate = value.strip()
    if "://" in candidate:
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise GuardrailViolation("Only valid HTTP(S) web addresses are allowed.")
        if parsed.username is not None or parsed.password is not None:
            raise GuardrailViolation("Web addresses containing credentials are not allowed.")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise GuardrailViolation("The web address contains an invalid port.") from exc
        candidate = parsed.hostname

    candidate = candidate.rstrip(".").lower()
    try:
        return candidate.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise GuardrailViolation("The web address contains an invalid domain.") from exc


def is_allowed_domain(
    value: str,
    *,
    allowed_domains: frozenset[str] = ALLOWED_WEB_DOMAINS,
) -> bool:
    """Return whether a hostname or HTTP(S) URL matches an allowlisted domain."""
    try:
        domain = _normalized_domain(value)
    except GuardrailViolation:
        return False
    normalized_allowlist = {
        _normalized_domain(allowed) for allowed in allowed_domains
    }
    return any(
        domain == allowed or domain.endswith(f".{allowed}")
        for allowed in normalized_allowlist
    )


def validate_web_domain(
    value: str,
    *,
    allowed_domains: frozenset[str] = ALLOWED_WEB_DOMAINS,
) -> None:
    if not is_allowed_domain(value, allowed_domains=allowed_domains):
        raise GuardrailViolation("The requested web domain is not allowlisted.")


def validate_local_application(
    value: str,
    *,
    allowed_apps: frozenset[str] = ALLOWED_LOCAL_APPS,
) -> None:
    app_name = value.strip().casefold()
    normalized_allowlist = {app.casefold() for app in allowed_apps}
    if app_name not in normalized_allowlist:
        raise GuardrailViolation("The requested local application is not allowlisted.")


def _validate_value(
    key: str,
    value: object,
    *,
    allowed_domains: frozenset[str],
    allowed_apps: frozenset[str],
) -> None:
    normalized_key = key.casefold()
    if isinstance(value, Mapping):
        for nested_key, nested_value in value.items():
            _validate_value(
                str(nested_key),
                nested_value,
                allowed_domains=allowed_domains,
                allowed_apps=allowed_apps,
            )
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_value(
                key,
                item,
                allowed_domains=allowed_domains,
                allowed_apps=allowed_apps,
            )
        return
    if not isinstance(value, str):
        return

    if normalized_key in _SHELL_ARGUMENT_NAMES and _SHELL_INJECTION_CHARACTERS.search(value):
        raise GuardrailViolation("Shell injection characters are not allowed.")
    if normalized_key in _URL_ARGUMENT_NAMES:
        validate_web_domain(value, allowed_domains=allowed_domains)
    elif normalized_key in _APP_ARGUMENT_NAMES:
        validate_local_application(value, allowed_apps=allowed_apps)


def validate_arguments(
    arguments: Mapping[str, object],
    *,
    allowed_domains: frozenset[str] = ALLOWED_WEB_DOMAINS,
    allowed_apps: frozenset[str] = ALLOWED_LOCAL_APPS,
) -> None:
    """Apply domain, application, and shell-input guardrails to tool arguments."""
    for key, value in arguments.items():
        _validate_value(
            str(key),
            value,
            allowed_domains=allowed_domains,
            allowed_apps=allowed_apps,
        )


def classify_action(
    action: str,
    arguments: Mapping[str, object] | None = None,
    *,
    safety: Classification = "safe",
) -> Classification:
    """Classify an action; potentially consequential operations need approval."""
    if safety == "requires_confirmation":
        return safety

    normalized_action = action.casefold()
    if (
        normalized_action == "open_app"
        and arguments is not None
        and set(arguments) == {"app_alias"}
        and isinstance(arguments["app_alias"], str)
        and arguments["app_alias"].casefold() in ALLOWED_LOCAL_APPS
    ):
        return "safe"
    if normalized_action in _CONFIRMATION_TOKENS:
        return "requires_confirmation"
    tokens = set(re.split(r"[^a-z0-9]+", normalized_action))
    if tokens & _CONFIRMATION_TOKENS:
        return "requires_confirmation"

    if arguments:
        for key in arguments:
            normalized_key = str(key).casefold()
            if normalized_key in _APP_ARGUMENT_NAMES | _SHELL_ARGUMENT_NAMES:
                return "requires_confirmation"
            if set(re.split(r"[^a-z0-9]+", normalized_key)) & _CONFIRMATION_TOKENS:
                return "requires_confirmation"
    return "safe"
