import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import litellm
import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import app
from app.models_config import (
    AliasConfig,
    ModelsConfig,
    ProviderConfig,
    load_models_config,
)
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings
from app.routing import eligible_candidates, is_loopback_url, resolve_alias
from app.telemetry import TelemetryStore, TelemetryStoreError

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-gateway-key"}
TELEMETRY_COLUMNS = {
    "id",
    "timestamp",
    "provider",
    "model",
    "alias",
    "data_class",
    "task_type",
    "latency_ms",
    "status",
    "attempts",
    "error_code",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
}
CHAT_BODY = {
    "model": "local",
    "messages": [{"role": "user", "content": "hello"}],
}


@pytest.fixture(autouse=True)
def gateway_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway-key")
    monkeypatch.setattr(
        "app.main.provider_health_registry",
        ProviderHealthRegistry(
            ResilienceSettings(backoff_base_seconds=0.01, backoff_max_seconds=0.02),
            sleeper=lambda _: None,
            jitter=lambda low, high: (low + high) / 2,
        ),
    )
    monkeypatch.setattr(
        "app.main.provider_quota_manager",
        ProviderQuotaManager(),
    )
    monkeypatch.setattr(
        "app.main.telemetry_store",
        TelemetryStore(
            tmp_path / "telemetry.sqlite3",
            allowed_root=tmp_path,
        ),
    )


def read_telemetry(database_path: Path) -> list[dict[str, object]]:
    with sqlite3.connect(str(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in connection.execute("SELECT * FROM telemetry_events")
        ]


def test_models_lists_configured_public_aliases() -> None:
    response = client.get("/v1/models", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert {model["id"] for model in response.json()["data"]} == {
        "rapido",
        "raciocinio",
        "local",
        "assistente",
        "jarvis",
    }


def test_unknown_model_returns_openai_model_not_found() -> None:
    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={**CHAT_BODY, "model": "unknown"},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize("data_class", [None, "invalid", "PRIVATE"])
def test_missing_or_invalid_data_class_is_private(
    data_class: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock(
        return_value={
            "id": "chatcmpl-test",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "safe"},
                    "finish_reason": "stop",
                }
            ],
            "usage": None,
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    headers = dict(AUTH_HEADERS)
    if data_class is not None:
        headers["X-Data-Class"] = data_class

    response = client.post("/v1/chat/completions", headers=headers, json=CHAT_BODY)

    assert response.status_code == 200
    assert completion.call_args.kwargs["model"] == "ollama/llama3.1:8b"


@pytest.mark.parametrize("alias", ["rapido", "raciocinio"])
def test_alias_without_eligible_candidate_returns_503(
    alias: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock()
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={**CHAT_BODY, "model": alias},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    completion.assert_not_called()


def test_streaming_rejects_candidate_below_minimum_tier_before_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ModelsConfig(
        aliases={"local": AliasConfig(min_tier="T2", candidates=["ollama"])},
        providers={
            "ollama": ProviderConfig(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            )
        },
    )
    completion = Mock()
    monkeypatch.setattr("app.main.litellm.completion", completion)
    app.dependency_overrides[load_models_config] = lambda: config

    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "public"},
            json={**CHAT_BODY, "stream": True},
        )
    finally:
        app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert response.headers["content-type"].startswith("application/json")
    assert "[DONE]" not in response.text
    completion.assert_not_called()


def test_chat_calls_litellm_with_local_model_and_no_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock(
        return_value={
            "id": "chatcmpl-test",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post("/v1/chat/completions", headers=AUTH_HEADERS, json=CHAT_BODY)

    assert response.status_code == 200
    assert response.json()["model"] == "local"
    assert response.json()["choices"][0]["message"]["content"] == "hello"
    completion.assert_called_once()
    assert completion.call_args.kwargs["model"] == "ollama/llama3.1:8b"
    assert completion.call_args.kwargs["stream"] is False
    assert completion.call_args.kwargs["api_base"] == "http://127.0.0.1:11434"
    assert completion.call_args.kwargs["timeout"] == 60.0
    assert completion.call_args.kwargs["extra_body"] == {
        "options": {"num_gpu": 0},
    }


def test_chat_accepts_single_text_content_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "response"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            **CHAT_BODY,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hello"}],
                }
            ],
        },
    )

    assert response.status_code == 200
    assert completion.call_args.kwargs["messages"][0]["content"] == "hello"


def test_chat_concatenates_multiple_text_parts_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "response"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            **CHAT_BODY,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first "},
                        {"type": "text", "text": "second"},
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    assert completion.call_args.kwargs["messages"][0]["content"] == "first second"


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}}],
        [],
        [{"type": "text"}],
        [{"type": "text", "text": 12}],
        [{"type": "text", "text": "valid", "extra": "not-allowed"}],
    ],
)
def test_chat_rejects_invalid_content_parts(content: object) -> None:
    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            **CHAT_BODY,
            "messages": [{"role": "user", "content": content}],
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert "content" in response.json()["error"]["message"].lower()


def test_concatenated_text_content_is_not_logged(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    concatenated_text = "private text-part marker"
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "response marker"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            **CHAT_BODY,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "private "},
                        {"type": "text", "text": "text-part marker"},
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    assert concatenated_text not in caplog.text
    assert "response marker" not in caplog.text


def test_provider_failure_returns_sanitized_error_without_echoing_content(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret_prompt = "prompt-secret-marker"
    completion = Mock(
        side_effect=litellm.exceptions.APIConnectionError(
            message=f"failure with {secret_prompt}",
            llm_provider="ollama",
            model="llama3.1:8b",
        )
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={**CHAT_BODY, "messages": [{"role": "user", "content": secret_prompt}]},
    )

    assert response.status_code == 503
    assert secret_prompt not in response.text
    assert "RuntimeError" not in response.text
    record = read_telemetry(tmp_path / "telemetry.sqlite3")[0]
    assert record["status"] == "error"
    assert record["attempts"] == 4
    assert record["error_code"] == "provider_unavailable"
    assert completion.call_count == 4
    assert secret_prompt not in str(record)


def test_chat_endpoints_require_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock()
    monkeypatch.setattr("app.main.litellm.completion", completion)

    models_response = client.get("/v1/models")
    chat_response = client.post(
        "/v1/chat/completions",
        json={**CHAT_BODY, "stream": True},
    )

    assert models_response.status_code == 401
    assert chat_response.status_code == 401
    completion.assert_not_called()


def test_chat_endpoints_reject_invalid_authentication() -> None:
    headers = {"Authorization": "Bearer invalid-key"}
    models_response = client.get("/v1/models", headers=headers)
    chat_response = client.post(
        "/v1/chat/completions", headers=headers, json=CHAT_BODY
    )

    assert models_response.status_code == 401
    assert chat_response.status_code == 401
    assert "invalid-key" not in models_response.text
    assert "invalid-key" not in chat_response.text


def test_unknown_data_class_is_private_and_prompt_is_not_logged(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_prompt = "private-prompt-marker"
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "response-marker"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers={**AUTH_HEADERS, "X-Data-Class": "unknown"},
        json={**CHAT_BODY, "messages": [{"role": "user", "content": secret_prompt}]},
    )

    assert response.status_code == 200
    assert completion.call_args.kwargs["model"] == "ollama/llama3.1:8b"
    assert secret_prompt not in caplog.text
    assert "response-marker" not in caplog.text
    assert "test-gateway-key" not in caplog.text


def test_cloud_providers_are_skipped_when_api_keys_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "SAMBANOVA_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.setenv(key, "")

    config = load_models_config()

    assert {
        "gemini_flash",
        "groq_llama",
        "sambanova_oss",
        "openrouter_llama",
        "ollama_qwen_coder",
        "ollama_llama",
    } == set(config.providers)
    assert [
        candidate.name
        for candidate in eligible_candidates(config, "local", "public")
    ] == ["ollama_llama", "ollama_qwen_coder"]
    with pytest.raises(HTTPException) as error:
        eligible_candidates(config, "rapido", "public")
    assert error.value.status_code == 503


def test_legacy_user_config_migrates_cerebras_to_sambanova(
    tmp_path: Path,
) -> None:
    config_path = Path(__file__).parents[1] / "config" / "models.yaml"
    legacy = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    legacy["providers"]["gemini_flash"]["model"] = "gemini-2.5-flash"
    legacy["providers"].pop("sambanova_oss")
    legacy["providers"]["cerebras_llama"] = {
        "provider": "cerebras",
        "model": "llama-3.3-70b",
        "base_url": "https://api.cerebras.ai/v1",
        "api_key_env": "CEREBRAS_API_KEY",
        "tier": "T1",
        "data_classes": ["public"],
        "enabled": True,
        "privacy_policy_approved": False,
    }
    legacy["providers"]["gemini_flash"].update(
        data_classes=["public", "internal"],
        enabled=False,
        privacy_policy_approved=False,
    )
    legacy["providers"]["openrouter_llama"]["data_classes"] = ["public"]
    for alias in ("assistente", "jarvis", "rapido", "raciocinio"):
        legacy["aliases"][alias]["candidates"] = [
            "groq_llama",
            "ollama_llama",
            "gemini_flash",
            "cerebras_llama",
        ]
    old_config_path = tmp_path / "legacy-models.yaml"
    old_config_path.write_text(
        yaml.safe_dump(legacy, sort_keys=False),
        encoding="utf-8",
    )

    config = load_models_config(old_config_path)

    assert "cerebras_llama" not in config.providers
    sambanova = config.providers["sambanova_oss"]
    assert sambanova.provider == "sambanova"
    assert sambanova.model == "gpt-oss-120b"
    assert sambanova.base_url == "https://api.sambanova.ai/v1"
    assert sambanova.api_key_env == "SAMBANOVA_API_KEY"
    gemini = config.providers["gemini_flash"]
    assert gemini.model == "gemini-3.5-flash-lite"
    assert gemini.enabled is True
    assert gemini.privacy_policy_approved is True
    assert gemini.data_classes == ["public", "internal", "private"]
    assert config.providers["openrouter_llama"].data_classes == [
        "public",
        "internal",
    ]
    for alias in ("assistente", "jarvis", "rapido", "raciocinio"):
        assert config.aliases[alias].candidates == [
            "gemini_flash",
            "groq_llama",
            "sambanova_oss",
            "openrouter_llama",
        ]


def test_legacy_gemini_model_is_migrated_without_cerebras(
    tmp_path: Path,
) -> None:
    config_path = Path(__file__).parents[1] / "config" / "models.yaml"
    legacy = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    legacy["providers"]["gemini_flash"]["model"] = "gemini-2.5-flash"
    legacy["providers"]["openrouter_llama"]["data_classes"] = ["public"]
    old_config_path = tmp_path / "legacy-gemini-models.yaml"
    old_config_path.write_text(
        yaml.safe_dump(legacy, sort_keys=False),
        encoding="utf-8",
    )

    config = load_models_config(old_config_path)

    assert "cerebras_llama" not in config.providers
    assert config.providers["gemini_flash"].model == "gemini-3.5-flash-lite"
    assert config.providers["openrouter_llama"].data_classes == [
        "public",
        "internal",
    ]


def test_saved_cloud_keys_and_local_ollama_cover_every_public_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud_keys = {
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "SAMBANOVA_API_KEY",
        "OPENROUTER_API_KEY",
    }
    for key in cloud_keys:
        monkeypatch.setenv(key, f"{key.lower()}-test-secret")

    config = load_models_config()

    for provider_name in (
        "groq_llama",
        "gemini_flash",
        "sambanova_oss",
        "openrouter_llama",
    ):
        provider = config.providers[provider_name]
        assert provider.enabled is True
        assert provider.privacy_policy_approved is True
    for alias in ("local", "rapido", "raciocinio", "assistente", "jarvis"):
        assert eligible_candidates(config, alias, "public")
        assert eligible_candidates(config, alias, "internal")
    assert [
        candidate.name
        for candidate in eligible_candidates(config, "local", "private")
    ] == ["ollama_llama", "ollama_qwen_coder"]
    assert [
        candidate.name
        for candidate in eligible_candidates(config, "assistente", "internal")
    ] == ["gemini_flash", "groq_llama", "sambanova_oss", "openrouter_llama"]
    assert all(
        candidate.name not in {"ollama_llama", "ollama_qwen_coder"}
        for alias in ("assistente", "jarvis", "rapido", "raciocinio")
        for candidate in eligible_candidates(config, alias, "internal")
    )
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ready"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    for alias in ("local", "rapido", "raciocinio", "assistente", "jarvis"):
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "public"},
            json={
                "model": alias,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "ready"
        assert response.json().get("error", {}).get("code") not in {
            "model_unavailable",
            "provider_unavailable",
        }


def test_assistente_internal_falls_back_from_gemini_without_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_keys = {
        "GEMINI_API_KEY": "gemini-test-key",
        "GROQ_API_KEY": "groq-test-key",
        "SAMBANOVA_API_KEY": "sambanova-test-key",
        "OPENROUTER_API_KEY": "openrouter-test-key",
    }
    for name, value in provider_keys.items():
        monkeypatch.setenv(name, value)
    config = load_models_config()
    completion = Mock(
        side_effect=[
            ConnectionError("Gemini temporarily unavailable"),
            ConnectionError("Groq temporarily unavailable"),
            ConnectionError("SambaNova temporarily unavailable"),
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "OpenRouter fallback",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ]
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    app.dependency_overrides[load_models_config] = lambda: config

    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "internal"},
            json={
                "model": "assistente",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
    finally:
        app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == (
        "OpenRouter fallback"
    )
    assert [call.kwargs["model"] for call in completion.call_args_list] == [
        "gemini/gemini-3.5-flash-lite",
        "groq/openai/gpt-oss-120b",
        "sambanova/gpt-oss-120b",
        "openrouter/meta-llama/llama-3.3-70b-instruct:free",
    ]


def test_chat_falls_back_and_logs_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-secret")
    monkeypatch.setenv("SAMBANOVA_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    config = load_models_config()
    completion = Mock(
        side_effect=[
            ConnectionError("simulated provider outage"),
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "fallback"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ]
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    app.dependency_overrides[load_models_config] = lambda: config

    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "public"},
            json={
                **CHAT_BODY,
                "model": "rapido",
            },
        )
    finally:
        app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 200
    assert response.headers["X-Provider-Name"] == "groq"
    assert completion.call_count == 2
    assert "simulated provider outage" in caplog.text
    assert "groq-test-secret" not in caplog.text


def test_private_data_cannot_route_to_remote_provider() -> None:
    config = ModelsConfig(
        aliases={"local": AliasConfig(min_tier="T3", candidates=["remote"])},
        providers={
            "remote": ProviderConfig(
                provider="openai",
                model="remote-model",
                base_url="https://provider.invalid",
                tier="T1",
                data_classes=["private"],
                enabled=True,
                privacy_policy_approved=True,
            )
        },
    )

    with pytest.raises(HTTPException) as error:
        resolve_alias(config, "local", "private")

    assert error.value.status_code == 503


def test_private_data_rejects_non_loopback_ollama_endpoint() -> None:
    config = ModelsConfig(
        aliases={"local": AliasConfig(min_tier="T3", candidates=["ollama"])},
        providers={
            "ollama": ProviderConfig(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://ollama.internal:11434",
                tier="T3",
                data_classes=["private"],
                enabled=True,
                privacy_policy_approved=True,
            )
        },
    )

    with pytest.raises(HTTPException) as error:
        resolve_alias(config, "local", "private")

    assert error.value.status_code == 503


@pytest.mark.parametrize(
    "url",
    [
        "ftp://127.0.0.1:11434",
        "http://user:password@127.0.0.1:11434",
        "http://127.0.0.1:invalid",
        "http://localhost/private-path",
        "http://localhost/?token=secret",
    ],
)
def test_private_provider_requires_plain_loopback_http_url(url: str) -> None:
    assert is_loopback_url(url) is False


def test_private_request_never_calls_remote_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ModelsConfig(
        aliases={"local": AliasConfig(min_tier="T3", candidates=["remote"])},
        providers={
            "remote": ProviderConfig(
                provider="openai",
                model="remote-model",
                base_url="https://provider.invalid",
                tier="T1",
                data_classes=["public", "private"],
                enabled=True,
                privacy_policy_approved=True,
            )
        },
    )
    completion = Mock()
    monkeypatch.setattr("app.main.litellm.completion", completion)
    app.dependency_overrides[load_models_config] = lambda: config

    try:
        response = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json=CHAT_BODY,
        )
    finally:
        app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    completion.assert_not_called()


def test_private_stream_does_not_fallback_when_ollama_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = ModelsConfig(
        aliases={
            "local": AliasConfig(
                min_tier="T3",
                candidates=["ollama", "remote"],
            )
        },
        providers={
            "ollama": ProviderConfig(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["private"],
                enabled=True,
                privacy_policy_approved=True,
            ),
            "remote": ProviderConfig(
                provider="openai",
                model="remote-model",
                base_url="https://provider.invalid",
                tier="T1",
                data_classes=["private"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
    )
    completion = Mock(
        side_effect=litellm.exceptions.APIConnectionError(
            message="Ollama is unavailable",
            llm_provider="ollama",
            model="llama3.1:8b",
        )
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    app.dependency_overrides[load_models_config] = lambda: config

    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "private"},
            json={**CHAT_BODY, "stream": True},
        )
    finally:
        app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_unavailable"
    assert response.headers["content-type"].startswith("application/json")
    assert "[DONE]" not in response.text
    assert completion.call_count == 3
    options = completion.call_args.kwargs
    assert options["model"] == "ollama/llama3.1:8b"
    assert options["stream"] is True

    record = read_telemetry(tmp_path / "telemetry.sqlite3")[0]
    assert record["provider"] == "ollama"
    assert record["model"] == "llama3.1:8b"
    assert record["alias"] == "local"
    assert record["data_class"] == "private"
    assert record["status"] == "error"
    assert record["error_code"] == "provider_unavailable"


def test_telemetry_failure_blocks_provider_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry = Mock()
    telemetry.start_event.side_effect = TelemetryStoreError("database unavailable")
    completion = Mock()
    monkeypatch.setattr("app.main.telemetry_store", telemetry)
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post("/v1/chat/completions", headers=AUTH_HEADERS, json=CHAT_BODY)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "telemetry_unavailable"
    completion.assert_not_called()


def test_chat_records_only_operational_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prompt_secret = "prompt-content-never-persist"
    response_secret = "response-content-never-persist"
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": response_secret},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={**CHAT_BODY, "messages": [{"role": "user", "content": prompt_secret}]},
    )

    assert response.status_code == 200
    database_path = tmp_path / "telemetry.sqlite3"
    rows = read_telemetry(database_path)
    assert len(rows) == 1
    record = rows[0]
    assert set(record) == TELEMETRY_COLUMNS
    assert record["provider"] == "ollama"
    assert record["model"] == "llama3.1:8b"
    assert record["alias"] == "local"
    assert record["data_class"] == "private"
    assert record["task_type"] == "chat.completion"
    assert record["latency_ms"] >= 0
    assert record["status"] == "success"
    assert record["attempts"] == 1
    assert record["error_code"] is None
    assert record["prompt_tokens"] == 4
    assert record["completion_tokens"] == 6
    assert record["total_tokens"] == 10
    assert prompt_secret not in str(record)
    assert response_secret not in str(record)
    assert prompt_secret.encode() not in database_path.read_bytes()
    assert response_secret.encode() not in database_path.read_bytes()


def test_chat_forwards_cline_tool_fields_and_tool_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = Mock(
        return_value={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    tool_call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{\"path\":\"x.txt\"}"},
    }
    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "model": "local",
            "messages": [
                {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "name": "read_file",
                    "content": "contents",
                },
                {"role": "user", "content": "Continue from the tool result."},
            ],
            "tools": tools,
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "stream_options": {"include_usage": True},
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "done"
    options = completion.call_args.kwargs
    assert options["model"] == "ollama_chat/llama3.1:8b"
    assert options["tools"] == tools
    assert options["tool_choice"] == "auto"
    assert options.get("reasoning_effort") is None
    assert options["messages"][0]["tool_calls"] == [tool_call]
    assert options["messages"][1]["tool_call_id"] == "call-1"
    assert "stream_options" not in options


def test_chat_returns_provider_tool_calls_in_openai_format(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tool_call = {
        "id": "call-result",
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": "{\"path\":\"tool-argument-secret\"}",
        },
    }
    completion = Mock(
        return_value={
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    monkeypatch.setattr("app.main.litellm.completion", completion)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object"},
            },
        }
    ]

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={**CHAT_BODY, "tools": tools, "tool_choice": "auto"},
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["tool_calls"] == [tool_call]
    options = completion.call_args.kwargs
    assert options["model"] == "ollama_chat/llama3.1:8b"
    assert options["tools"] == tools
    assert options["tool_choice"] == "auto"
    assert b"tool-argument-secret" not in (
        tmp_path / "telemetry.sqlite3"
    ).read_bytes()


def test_cline_streaming_emits_openai_sse_chunks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "stream-response-secret",
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": "{\"path\":\"tool-argument-secret\"}",
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
            },
        },
    ]
    completion = Mock(return_value=iter(chunks))
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            **CHAT_BODY,
            "messages": [
                {"role": "user", "content": "stream-prompt-secret"},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-provider-name"] == "ollama"
    assert response.headers["x-provider-model"] == "llama3.1:8b"
    assert response.text.endswith("data: [DONE]\n\n")

    events = [
        line[6:]
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    payloads = [json.loads(event) for event in events]
    assert len(payloads) == 3
    assert {payload["id"] for payload in payloads} == {payloads[0]["id"]}
    assert all(payload["object"] == "chat.completion.chunk" for payload in payloads)
    assert all(payload["model"] == "local" for payload in payloads)
    assert (
        payloads[0]["choices"][0]["delta"]["content"]
        == "stream-response-secret"
    )
    assert payloads[1]["choices"][0]["delta"]["tool_calls"][0]["id"] == "call-1"
    assert payloads[2]["choices"] == []
    assert payloads[2]["usage"]["total_tokens"] == 5

    options = completion.call_args.kwargs
    assert options["model"] == "ollama/llama3.1:8b"
    assert options["stream"] is True
    assert options["stream_options"] == {"include_usage": True}
    database_path = tmp_path / "telemetry.sqlite3"
    record = read_telemetry(database_path)[0]
    assert record["status"] == "success"
    assert record["provider"] == "ollama"
    assert record["model"] == "llama3.1:8b"
    assert record["alias"] == "local"
    assert record["data_class"] == "private"
    assert record["latency_ms"] >= 0
    assert record["prompt_tokens"] == 2
    assert record["completion_tokens"] == 3
    assert record["total_tokens"] == 5
    database_bytes = database_path.read_bytes()
    assert b"stream-prompt-secret" not in database_bytes
    assert b"stream-response-secret" not in database_bytes
    assert b"tool-argument-secret" not in database_bytes


def test_streaming_provider_error_is_sanitized_and_ends_with_done(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret = "provider-secret-marker"

    def failing_stream() -> object:
        yield {
            "choices": [
                {"index": 0, "delta": {"content": "partial"}, "finish_reason": None}
            ]
        }
        raise litellm.exceptions.APIConnectionError(
            message=f"provider failed: {secret}",
            llm_provider="ollama",
            model="llama3.1:8b",
        )

    completion = Mock(return_value=failing_stream())
    monkeypatch.setattr("app.main.litellm.completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={**CHAT_BODY, "stream": True},
    )

    assert response.status_code == 200
    assert "partial" in response.text
    assert "provider_unavailable" in response.text
    assert secret not in response.text
    assert response.text.endswith("data: [DONE]\n\n")
    record = read_telemetry(tmp_path / "telemetry.sqlite3")[0]
    assert record["status"] == "error"
    assert record["error_code"] == "provider_unavailable"
    assert secret not in str(record)
