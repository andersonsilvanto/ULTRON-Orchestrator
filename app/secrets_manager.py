import os
from typing import Final

try:
    import keyring as _keyring
    from keyring.errors import KeyringError as _KeyringError
except ImportError:
    _keyring = None
    _KEYRING_ERRORS: tuple[type[Exception], ...] = (ImportError, OSError)
else:
    _KEYRING_ERRORS = (ImportError, _KeyringError, OSError)

SERVICE_NAME: Final = "ULTRON-Orchestrator"
_SECRET_ENV_NAMES: Final = {
    "gateway_token": "GATEWAY_API_KEY",
    "GROQ_API_KEY": "GROQ_API_KEY",
    "GEMINI_API_KEY": "GEMINI_API_KEY",
    "SAMBANOVA_API_KEY": "SAMBANOVA_API_KEY",
    "OPENROUTER_API_KEY": "OPENROUTER_API_KEY",
}
_RETIRED_SECRET_ACCOUNT_NAMES: Final = frozenset({"CEREBRAS_API_KEY"})
_KEYRING_ACCOUNT_NAMES: Final = frozenset(_SECRET_ENV_NAMES)
_ACCOUNT_BY_ENV_NAME: Final = {
    env_name: account_name
    for account_name, env_name in _SECRET_ENV_NAMES.items()
}


class SecretStoreUnavailable(RuntimeError):
    """Raised when the operating-system credential store cannot be accessed."""


def _get_backend():
    if _keyring is None:
        raise SecretStoreUnavailable("The system credential store is unavailable.")
    try:
        if os.name == "nt":
            from keyring.backends.Windows import WinVaultKeyring

            backend = WinVaultKeyring()
        else:
            backend = _keyring.get_keyring()
        priority = getattr(backend, "priority", None)
        if isinstance(priority, (int, float)) and priority < 0:
            raise SecretStoreUnavailable(
                "The system credential store has no usable backend."
            )
        return backend
    except _KEYRING_ERRORS as exc:
        raise SecretStoreUnavailable(
            "The system credential store is unavailable."
        ) from exc


def get_keyring_secret(account_name: str) -> str | None:
    """Read one secret directly from the OS keyring without environment fallback."""
    if account_name not in _KEYRING_ACCOUNT_NAMES:
        raise ValueError("The requested credential name is not supported.")
    backend = _get_backend()
    try:
        return backend.get_password(SERVICE_NAME, account_name)
    except _KEYRING_ERRORS as exc:
        raise SecretStoreUnavailable(
            "The system credential store could not read this credential."
        ) from exc


def get_secret(name: str) -> str | None:
    """Read a supported credential from keyring, then fall back to its environment variable."""
    account_name = (
        name
        if name in _KEYRING_ACCOUNT_NAMES
        else _ACCOUNT_BY_ENV_NAME.get(name)
    )
    env_name = _SECRET_ENV_NAMES.get(account_name, name)
    if account_name is not None:
        try:
            stored_value = get_keyring_secret(account_name)
        except SecretStoreUnavailable:
            stored_value = None
        if stored_value is not None:
            return stored_value
    return os.getenv(env_name)


def set_secret(account_name: str, value: str) -> None:
    """Persist a supported credential in the OS keyring; never writes to a file."""
    if account_name not in _KEYRING_ACCOUNT_NAMES:
        raise ValueError("The requested credential name is not supported.")
    normalized_value = value.strip()
    if not normalized_value or len(normalized_value) > 4096:
        raise ValueError("Credential values must contain 1 to 4096 characters.")

    backend = _get_backend()
    try:
        backend.set_password(SERVICE_NAME, account_name, normalized_value)
    except _KEYRING_ERRORS as exc:
        raise SecretStoreUnavailable(
            "The system credential store could not save this credential."
        ) from exc


def remove_retired_credentials() -> tuple[str, ...]:
    backend = _get_backend()
    removed: list[str] = []
    for account_name in _RETIRED_SECRET_ACCOUNT_NAMES:
        try:
            if backend.get_password(SERVICE_NAME, account_name) is None:
                continue
            backend.delete_password(SERVICE_NAME, account_name)
        except _KEYRING_ERRORS as exc:
            raise SecretStoreUnavailable(
                "The system credential store could not remove a retired credential."
            ) from exc
        removed.append(account_name)
    return tuple(removed)


def secret_is_configured(name: str) -> bool:
    """Return whether a credential is present without exposing its value."""
    value = get_secret(name)
    return bool(value and value.strip() and value != "change-me")


def keyring_is_available() -> bool:
    """Return whether the selected OS keyring backend can be initialized."""
    try:
        _get_backend()
    except SecretStoreUnavailable:
        return False
    return True
