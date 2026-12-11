import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import litellm
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import main
from app.models_config import (
    AliasConfig,
    DataClass,
    ModelsConfig,
    ProviderConfig,
    Tier,
    load_models_config,
)
from app.quota import ProviderQuotaManager
from app.resilience import (
    ProviderHealthRegistry,
    ResilienceSettings,
    invoke_with_resilience,
)
from app.routing import ProviderCandidate, RouteTarget, eligible_candidates
from app.telemetry import TelemetryStore

client = TestClient(main.app)
AUTH_HEADERS = {"Authorization": "Bearer test-gateway-key"}
CHAT_BODY = {
    "model": "local",
    "messages": [{"role": "user", "content": "hello"}],
}


@pytest.fixture(autouse=True)
def isolate_resilience_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> ProviderHealthRegistry:
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway-key")
    registry = ProviderHealthRegistry(
        ResilienceSettings(backoff_base_seconds=0.5, backoff_max_seconds=2.0),
        sleeper=lambda _: None,
        jitter=lambda low, high: (low + high) / 2,
    )
    monkeypatch.setattr(main, "provider_health_registry", registry)
    monkeypatch.setattr(main, "provider_quota_manager", ProviderQuotaManager())
    monkeypatch.setattr(
        main,
        "telemetry_store",
        TelemetryStore(tmp_path / "telemetry.sqlite3", allowed_root=tmp_path),
    )
    return registry


def _configured_provider(
    *,
    provider: str,
    model: str,
    base_url: str,
    tier: Tier,
    data_classes: list[DataClass],
    enabled: bool = True,
) -> ProviderConfig:
    return ProviderConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        tier=tier,
        data_classes=data_classes,
        enabled=enabled,
        privacy_policy_approved=True,
    )


def _read_events(database_path: Path) -> list[dict[str, object]]:
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in connection.execute("SELECT * FROM telemetry_events")
        ]


def test_retry_after_and_exponential_backoff_are_applied() -> None:
    retry_after_error = litellm.exceptions.APIError(
        status_code=429,
        message="rate limited",
        llm_provider="openai",
        model="model",
    )
    retry_after_error.headers = {"Retry-After": "7"}
    transient_error = litellm.exceptions.APIError(
        status_code=503,
        message="temporarily unavailable",
        llm_provider="openai",
        model="model",
    )
    delays: list[float] = []
    candidate = ProviderCandidate(
        name="remote",
        target=RouteTarget(
            provider="openai",
            model="model",
            base_url="https://provider.invalid",
        ),
    )
    registry = ProviderHealthRegistry(
        ResilienceSettings(backoff_base_seconds=0.5, backoff_max_seconds=2.0),
        sleeper=delays.append,
        jitter=lambda low, high: max(low, high),
    )

    for error in (retry_after_error, transient_error):
        attempts = 0

        def operation(
            _: ProviderCandidate,
            retry_error: Exception = error,
        ) -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise retry_error
            return "ok"

        result = invoke_with_resilience([candidate], operation, registry)
        assert result.response == "ok"

    assert delays == [7.0, 0.5]


def test_provider_enters_cooldown_and_recovers_after_expiration() -> None:
    now = [10.0]
    registry = ProviderHealthRegistry(
        ResilienceSettings(
            failure_threshold=2,
            cooldown_seconds=5,
            backoff_base_seconds=0.1,
        ),
        clock=lambda: now[0],
        wall_clock=lambda: 1_700_000_000 + now[0],
    )

    registry.record_failure("local", "connection_error")
    registry.record_failure("local", "timeout")

    cooldown = registry.snapshot("local")
    assert cooldown.status == "cooldown"
    assert cooldown.consecutive_failures == 2
    assert cooldown.last_error == "timeout"
    assert cooldown.cooldown_seconds_remaining == 5

    now[0] += 5
    recovered = registry.snapshot("local")
    assert recovered.status == "healthy"
    assert recovered.consecutive_failures == 0
    assert recovered.cooldown_seconds_remaining == 0


@pytest.mark.parametrize(
    ("data_class", "provider", "tier", "allowed_classes"),
    [
        ("public", "ollama", "T3", ["public"]),
        ("public", "openai", "T1", ["internal"]),
    ],
)
def test_fallback_candidates_must_meet_tier_and_data_class(
    data_class: DataClass,
    provider: str,
    tier: Tier,
    allowed_classes: list[DataClass],
) -> None:
    config = ModelsConfig(
        aliases={"local": AliasConfig(min_tier="T2", candidates=["candidate"])},
        providers={
            "candidate": _configured_provider(
                provider=provider,
                model="candidate-model",
                base_url=(
                    "http://127.0.0.1:11434"
                    if provider == "ollama"
                    else "https://provider.invalid"
                ),
                tier=tier,
                data_classes=allowed_classes,
            )
        },
    )

    with pytest.raises(HTTPException) as error:
        eligible_candidates(config, "local", data_class)

    assert error.value.status_code == 503


def test_chat_fallback_records_the_provider_that_succeeded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = ModelsConfig(
        aliases={
            "local": AliasConfig(min_tier="T3", candidates=["remote", "local"])
        },
        providers={
            "remote": _configured_provider(
                provider="openai",
                model="remote-model",
                base_url="https://provider.invalid",
                tier="T1",
                data_classes=["public"],
            ),
            "local": _configured_provider(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public"],
            ),
        },
    )
    remote_error = litellm.exceptions.APIError(
        status_code=503,
        message="unavailable",
        llm_provider="openai",
        model="remote-model",
    )

    def completion(**kwargs: Any) -> dict[str, object]:
        if kwargs["model"] == "openai/remote-model":
            raise remote_error
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ]
        }

    monkeypatch.setattr(main.litellm, "completion", completion)
    main.app.dependency_overrides[load_models_config] = lambda: config
    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "public"},
            json=CHAT_BODY,
        )
    finally:
        main.app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 200
    event = _read_events(tmp_path / "telemetry.sqlite3")[0]
    assert event["provider"] == "ollama"
    assert event["model"] == "llama3.1:8b"
    assert event["attempts"] == 2


def test_private_request_never_falls_back_to_remote_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ModelsConfig(
        aliases={
            "local": AliasConfig(min_tier="T3", candidates=["local", "remote"])
        },
        providers={
            "local": _configured_provider(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["private"],
            ),
            "remote": _configured_provider(
                provider="openai",
                model="remote-model",
                base_url="https://provider.invalid",
                tier="T1",
                data_classes=["private"],
            ),
        },
    )
    completion = Mock(
        side_effect=litellm.exceptions.APIConnectionError(
            message="local provider unavailable",
            llm_provider="ollama",
            model="llama3.1:8b",
        )
    )
    monkeypatch.setattr(main.litellm, "completion", completion)
    main.app.dependency_overrides[load_models_config] = lambda: config
    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "private"},
            json=CHAT_BODY,
        )
    finally:
        main.app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 503
    assert completion.call_count == 3
    assert all(
        call.kwargs["model"] == "ollama/llama3.1:8b"
        for call in completion.call_args_list
    )


def test_health_providers_is_authenticated_and_does_not_expose_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_url = "https://user:url-secret@provider.invalid/path?key=query-secret"
    config = ModelsConfig(
        providers={
            "remote": _configured_provider(
                provider="openai",
                model="remote-model",
                base_url=secret_url,
                tier="T1",
                data_classes=["public", "internal"],
            ),
            "disabled": _configured_provider(
                provider="ollama",
                model="disabled-model",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public"],
                enabled=False,
            ),
            "cooldown": _configured_provider(
                provider="ollama",
                model="cooldown-model",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public"],
            ),
        }
    )
    monkeypatch.setenv("GEMINI_API_KEY", "api-key-secret")
    for _ in range(3):
        main.provider_health_registry.record_failure("cooldown", "server_error")
    main.app.dependency_overrides[load_models_config] = lambda: config
    try:
        unauthorized = client.get("/health/providers")
        response = client.get("/health/providers", headers=AUTH_HEADERS)
    finally:
        main.app.dependency_overrides.pop(load_models_config, None)

    assert unauthorized.status_code == 401
    assert response.status_code == 200
    assert "url-secret" not in response.text
    assert "query-secret" not in response.text
    assert "api-key-secret" not in response.text
    providers = {item["name"]: item for item in response.json()["providers"]}
    assert providers["remote"]["status"] == "healthy"
    assert providers["remote"]["tier"] == "T1"
    assert providers["disabled"]["status"] == "disabled"
    assert providers["cooldown"]["status"] == "cooldown"
    assert providers["cooldown"]["last_error"] == "server_error"
