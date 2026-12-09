from collections.abc import Iterator
from unittest.mock import Mock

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


def test_api_settings_endpoints_require_gateway_authentication(
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, keyring = keyring_client
    keyring.set_password("ULTRON-Orchestrator", "gateway_token", GATEWAY_TOKEN)

    status_response = client.get("/api/settings/keys")
    reveal_response = client.get("/api/settings/keys?reveal=true")
    update_response = client.post(
        "/api/settings/keys",
        json={"groq_api_key": "must-not-be-saved"},
    )
    test_response = client.post(
        "/api/settings/keys/test",
        json={"provider": "groq", "api_key": "must-not-be-tested"},
    )

    assert status_response.status_code == 401
    assert reveal_response.status_code == 401
    assert update_response.status_code == 401
    assert test_response.status_code == 401
    assert "must-not-be-saved" not in update_response.text
    assert "must-not-be-tested" not in test_response.text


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


def test_server_startup_generates_gateway_token_in_keyring(
    monkeypatch: pytest.MonkeyPatch,
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, keyring = keyring_client
    generated_token = "generated-startup-token"
    monkeypatch.setattr(main.secrets, "token_urlsafe", lambda size: generated_token)
    monkeypatch.setattr(
        main,
        "_probe_ollama",
        lambda config: {
            "configured": False,
            "connected": False,
            "status": "offline",
            "message": "offline",
            "latency_ms": 0.0,
            "models": [],
        },
    )

    with client:
        assert keyring.get_password("ULTRON-Orchestrator", "gateway_token") == (
            generated_token
        )
        response = client.get(
            "/api/settings/keys",
            headers={"Authorization": f"Bearer {generated_token}"},
        )

    monkeypatch.setattr(
        main.secrets,
        "token_urlsafe",
        lambda size: pytest.fail("An existing gateway token must not be rotated."),
    )
    main._ensure_gateway_token()

    assert response.status_code == 200
    assert response.json()["gateway_token"]["configured"] is True
    assert generated_token not in response.text


def test_api_settings_keys_masks_secrets_and_reveals_only_requested_key(
    monkeypatch: pytest.MonkeyPatch,
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, keyring = keyring_client
    keyring.set_password("ULTRON-Orchestrator", "gateway_token", GATEWAY_TOKEN)
    keyring.set_password("ULTRON-Orchestrator", "GROQ_API_KEY", "groq-secret-abcd")
    keyring.set_password(
        "ULTRON-Orchestrator",
        "GEMINI_API_KEY",
        "gemini-secret-wxyz",
    )
    monkeypatch.setattr(
        main,
        "_probe_ollama",
        lambda config: {
            "configured": False,
            "connected": False,
            "status": "offline",
            "message": "Ollama offline.",
            "latency_ms": 1.0,
            "models": [],
        },
    )
    headers = {"Authorization": f"Bearer {GATEWAY_TOKEN}"}

    status_response = client.get("/api/settings/keys", headers=headers)

    assert status_response.status_code == 200
    status_data = status_response.json()
    assert status_data["groq_api_key"] == {
        "configured": True,
        "masked": "****abcd",
    }
    assert status_data["gemini_api_key"]["masked"] == "****wxyz"
    assert "groq-secret-abcd" not in status_response.text
    assert "gemini-secret-wxyz" not in status_response.text

    reveal_response = client.get(
        "/api/settings/keys?reveal=true&reveal_name=groq_api_key",
        headers=headers,
    )
    assert reveal_response.status_code == 200
    reveal_data = reveal_response.json()
    assert reveal_data["groq_api_key"]["value"] == "groq-secret-abcd"
    assert "value" not in reveal_data["gemini_api_key"]


def test_api_settings_save_reloads_and_activates_gemini_provider(
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, keyring = keyring_client
    keyring.set_password("ULTRON-Orchestrator", "gateway_token", GATEWAY_TOKEN)

    response = client.post(
        "/api/settings/keys",
        headers={"Authorization": f"Bearer {GATEWAY_TOKEN}"},
        json={"gemini_api_key": "gemini-api-secret"},
    )

    assert response.status_code == 200
    assert response.json()["router_reloaded"] is True
    assert keyring.get_password("ULTRON-Orchestrator", "GEMINI_API_KEY") == (
        "gemini-api-secret"
    )
    assert main.load_models_config().providers["gemini_flash"].enabled is True
    assert "gemini-api-secret" not in response.text


def test_api_settings_can_regenerate_gateway_token(
    monkeypatch: pytest.MonkeyPatch,
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    _, keyring = keyring_client
    client = TestClient(
        main.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    )
    keyring.set_password("ULTRON-Orchestrator", "gateway_token", GATEWAY_TOKEN)
    generated_token = "rotated-by-regeneration"
    monkeypatch.setattr(main.secrets, "token_urlsafe", lambda size: generated_token)

    response = client.post(
        "/api/settings/keys",
        headers={
            "Authorization": f"Bearer {GATEWAY_TOKEN}",
            "Origin": "http://127.0.0.1:8000",
        },
        json={"regenerate_gateway_token": True},
    )

    assert response.status_code == 200
    assert keyring.get_password("ULTRON-Orchestrator", "gateway_token") == (
        generated_token
    )
    assert generated_token not in response.text
    assert "httponly" in response.headers["set-cookie"].casefold()


@pytest.mark.parametrize(
    ("provider", "expected_url", "expected_header"),
    [
        (
            "groq",
            "https://api.groq.com/openai/v1/models",
            ("Authorization", "Bearer provider-test-secret"),
        ),
        (
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/models",
            ("x-goog-api-key", "provider-test-secret"),
        ),
    ],
)
def test_provider_connection_test_returns_latency_without_echoing_key(
    monkeypatch: pytest.MonkeyPatch,
    keyring_client: tuple[TestClient, _MemoryKeyring],
    provider: str,
    expected_url: str,
    expected_header: tuple[str, str],
) -> None:
    client, keyring = keyring_client
    keyring.set_password("ULTRON-Orchestrator", "gateway_token", GATEWAY_TOKEN)
    response_from_provider = Mock(is_error=False, status_code=200)
    request_arguments: dict[str, object] = {}

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> Mock:
        request_arguments.update(url=url, headers=headers, timeout=timeout)
        return response_from_provider

    monkeypatch.setattr(main.httpx, "get", fake_get)

    response = client.post(
        "/api/settings/keys/test",
        headers={"Authorization": f"Bearer {GATEWAY_TOKEN}"},
        json={"provider": provider, "api_key": "provider-test-secret"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["latency_ms"] >= 0
    assert request_arguments["url"] == expected_url
    assert request_arguments["headers"] == {expected_header[0]: expected_header[1]}
    assert "provider-test-secret" not in response.text


def test_ollama_connection_test_uses_local_status_and_no_api_key(
    monkeypatch: pytest.MonkeyPatch,
    keyring_client: tuple[TestClient, _MemoryKeyring],
) -> None:
    client, keyring = keyring_client
    keyring.set_password("ULTRON-Orchestrator", "gateway_token", GATEWAY_TOKEN)
    monkeypatch.setattr(
        main,
        "_probe_ollama",
        lambda config: {
            "configured": True,
            "connected": True,
            "status": "ok",
            "message": "Ollama ativo · 1 modelo disponível.",
            "latency_ms": 12.5,
            "models": ["llama3.1:8b"],
        },
    )

    response = client.post(
        "/api/settings/keys/test",
        headers={"Authorization": f"Bearer {GATEWAY_TOKEN}"},
        json={"provider": "ollama"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["latency_ms"] == 12.5


def test_local_status_remains_available_if_keyring_bootstrap_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("CEREBRAS_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        secrets_manager,
        "_get_backend",
        lambda: (_ for _ in ()).throw(
            secrets_manager.SecretStoreUnavailable("unavailable")
        ),
    )
    monkeypatch.setattr(
        main,
        "_probe_ollama",
        lambda config: {
            "configured": False,
            "connected": False,
            "status": "offline",
            "message": "Ollama offline.",
            "latency_ms": 1.0,
            "models": [],
        },
    )
    client = TestClient(
        main.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    )

    response = client.get(
        "/api/settings/keys",
        headers={"Origin": "http://127.0.0.1:8000"},
    )

    assert response.status_code == 200
    assert response.json()["active_engine"] is False
    assert response.json()["keyring_available"] is False
    reveal_response = client.get(
        "/api/settings/keys?reveal=true",
        headers={"Origin": "http://127.0.0.1:8000"},
    )
    assert reveal_response.status_code == 403
