from pathlib import Path
from unittest.mock import Mock

import pytest

from app import secrets_manager


def test_secret_manager_reads_and_writes_credential_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock()
    backend.get_password.return_value = "vault-token"
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: backend)

    assert secrets_manager.get_secret("gateway_token") == "vault-token"
    secrets_manager.set_secret("GROQ_API_KEY", " groq-secret ")

    backend.get_password.assert_called_once_with(
        "ULTRON-Orchestrator",
        "gateway_token",
    )
    backend.set_password.assert_called_once_with(
        "ULTRON-Orchestrator",
        "GROQ_API_KEY",
        "groq-secret",
    )


def test_cli_prefers_the_gateway_token_from_keyring(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from app import cli

    backend = Mock()
    backend.get_password.return_value = "vault-token"
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: backend)
    monkeypatch.setenv("GATEWAY_API_KEY", "environment-token")

    assert cli.load_gateway_key(env_file=tmp_path / "missing.env") == "vault-token"


def test_secret_manager_falls_back_to_environment_when_keyring_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "environment-secret")

    def unavailable_backend() -> object:
        raise secrets_manager.SecretStoreUnavailable("unavailable")

    monkeypatch.setattr(secrets_manager, "_get_backend", unavailable_backend)

    assert secrets_manager.get_secret("GEMINI_API_KEY") == "environment-secret"
    assert secrets_manager.secret_is_configured("GEMINI_API_KEY") is True
    with pytest.raises(secrets_manager.SecretStoreUnavailable):
        secrets_manager.set_secret("GEMINI_API_KEY", "new-secret")


def test_secret_manager_rejects_unknown_keyring_accounts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock()
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: backend)

    with pytest.raises(ValueError, match="not supported"):
        secrets_manager.set_secret("OTHER_API_KEY", "secret")
    backend.set_password.assert_not_called()


def test_secret_manager_does_not_treat_placeholder_as_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "change-me")
    monkeypatch.setattr(
        secrets_manager,
        "_get_backend",
        lambda: (_ for _ in ()).throw(
            secrets_manager.SecretStoreUnavailable("unavailable")
        ),
    )

    assert secrets_manager.secret_is_configured("gateway_token") is False


def test_auto_login_uses_environment_fallback_when_keyring_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.security import get_auto_login_token

    monkeypatch.setenv("GATEWAY_API_KEY", "environment-gateway-token")
    monkeypatch.setattr(
        secrets_manager,
        "_get_backend",
        lambda: (_ for _ in ()).throw(
            secrets_manager.SecretStoreUnavailable("unavailable")
        ),
    )

    assert get_auto_login_token() == "environment-gateway-token"
