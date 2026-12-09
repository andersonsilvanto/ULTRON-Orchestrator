from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app import main, secrets_manager
from app.models_config import (
    ProviderConfig,
    provider_api_key,
    provider_credentials_available,
)

GATEWAY_TOKEN = "test-gateway-token"


class _MemoryKeyring:
    def __init__(self) -> None:
        self.credentials: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, account: str) -> str | None:
        return self.credentials.get((service, account))

    def set_password(self, service: str, account: str, value: str) -> None:
        self.credentials[(service, account)] = value


@pytest.fixture
def keyring_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, _MemoryKeyring]]:
    monkeypatch.setenv("GATEWAY_API_KEY", GATEWAY_TOKEN)
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    keyring = _MemoryKeyring()
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: keyring)
    yield TestClient(main.app), keyring


def test_settings_endpoints_store_credentials_and_return_only_status(
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, _ = keyring_client
    secrets_to_save = {
        "gateway_token": "rotated-gateway-token",
        "GROQ_API_KEY": "groq-secret-value",
        "GEMINI_API_KEY": "gemini-secret-value",
    }

    response = client.post(
        "/settings/keys",
        headers={"Authorization": f"Bearer {GATEWAY_TOKEN}"},
        json=secrets_to_save,
    )

    assert response.status_code == 200
    assert response.json() == {
        "gateway_token": True,
        "GROQ_API_KEY": True,
        "GEMINI_API_KEY": True,
    }
    assert all(value not in response.text for value in secrets_to_save.values())

    status_response = client.get(
        "/settings/keys/status",
        headers={"Authorization": "Bearer rotated-gateway-token"},
    )
    assert status_response.status_code == 200
    groq_provider = ProviderConfig(
        provider="groq",
        model="test-model",
        base_url="https://api.example.test",
        api_key_env="GROQ_API_KEY",
        tier="T1",
        enabled=True,
    )
    assert provider_api_key(groq_provider) == "groq-secret-value"
    assert provider_credentials_available(groq_provider) is True
    unauthorized = client.get(
        "/settings/keys/status",
        headers={"Authorization": f"Bearer {GATEWAY_TOKEN}"},
    )
    assert unauthorized.status_code == 401


def test_settings_endpoints_require_gateway_authentication(
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, _ = keyring_client

    status_response = client.get("/settings/keys/status")
    update_response = client.post(
        "/settings/keys",
        json={"GROQ_API_KEY": "must-not-be-saved"},
    )

    assert status_response.status_code == 401
    assert update_response.status_code == 401
    assert "must-not-be-saved" not in update_response.text


def test_local_hud_can_bootstrap_keyring_and_use_http_only_auto_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    keyring = _MemoryKeyring()
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: keyring)
    client = TestClient(
        main.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    )
    origin = {"Origin": "http://127.0.0.1:8000"}

    bootstrap = client.post(
        "/settings/keys",
        headers=origin,
        json={
            "gateway_token": "first-run-token",
            "GROQ_API_KEY": "groq-first-run-secret",
        },
    )
    assert bootstrap.status_code == 200
    assert "first-run-token" not in bootstrap.text

    client.cookies.clear()
    auto_login = client.post("/settings/keys/auto-login", headers=origin)

    assert auto_login.status_code == 200
    assert auto_login.json() == {"authenticated": True}
    assert "httponly" in auto_login.headers["set-cookie"].casefold()
    assert "first-run-token" not in auto_login.text

    status_response = client.get("/settings/keys/status", headers=origin)
    assert status_response.status_code == 200
    assert status_response.json() == {
        "gateway_token": True,
        "GROQ_API_KEY": True,
        "GEMINI_API_KEY": False,
    }


def test_auto_login_rejects_non_local_or_cross_origin_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keyring = _MemoryKeyring()
    keyring.set_password(
        "ULTRON-Orchestrator",
        "gateway_token",
        "stored-token",
    )
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: keyring)
    client = TestClient(
        main.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    )

    response = client.post(
        "/settings/keys/auto-login",
        headers={"Origin": "http://attacker.example"},
    )

    assert response.status_code == 403
    assert "stored-token" not in response.text
