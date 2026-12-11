import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.evaluator import evaluate_provider
from app.models_config import (
    AliasConfig,
    ModelsConfig,
    ProviderConfig,
    Tier,
    load_models_config,
)
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings
from app.telemetry import TelemetryStore

client = TestClient(main.app)
AUTH_HEADERS = {"Authorization": "Bearer test-gateway-key"}
CHAT_BODY = {
    "model": "quota-test",
    "messages": [{"role": "user", "content": "hello"}],
}


@pytest.fixture(autouse=True)
def quota_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> ProviderQuotaManager:
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway-key")
    manager = ProviderQuotaManager()
    monkeypatch.setattr(main, "provider_quota_manager", manager)
    monkeypatch.setattr(
        main,
        "provider_health_registry",
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: max(low, high),
        ),
    )
    monkeypatch.setattr(
        main,
        "telemetry_store",
        TelemetryStore(tmp_path / "telemetry.sqlite3", allowed_root=tmp_path),
    )
    return manager


def _provider(
    *,
    provider: str,
    model: str,
    tier: Tier,
    rpm_limit: int = 60,
    rpd_limit: int = 1000,
    max_tokens_per_request: int = 4096,
) -> ProviderConfig:
    return ProviderConfig(
        provider=provider,
        model=model,
        base_url=(
            "http://127.0.0.1:11434"
            if provider == "ollama"
            else "https://provider.invalid"
        ),
        tier=tier,
        data_classes=["public"],
        enabled=True,
        privacy_policy_approved=True,
        rpm_limit=rpm_limit,
        rpd_limit=rpd_limit,
        max_tokens_per_request=max_tokens_per_request,
    )


def _successful_completion(**_: Any) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ]
    }


@pytest.mark.parametrize("window", ["minute", "day"])
def test_exhausted_provider_quota_falls_back_to_eligible_candidate(
    window: str,
    monkeypatch: pytest.MonkeyPatch,
    quota_manager: ProviderQuotaManager,
) -> None:
    capped_provider = _provider(
        provider="openai",
        model="capped-model",
        tier="T1",
        rpm_limit=1 if window == "minute" else 60,
        rpd_limit=1 if window == "day" else 1000,
    )
    config = ModelsConfig(
        aliases={
            "quota-test": AliasConfig(
                min_tier="T2",
                candidates=["capped", "fallback"],
            )
        },
        providers={
            "capped": capped_provider,
            "fallback": _provider(
                provider="ollama",
                model="fallback-model",
                tier="T2",
            ),
        },
    )
    assert quota_manager.try_reserve("capped", capped_provider)
    completion = Mock(side_effect=_successful_completion)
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
    completion.assert_called_once()
    assert completion.call_args.kwargs["model"] == "ollama/fallback-model"


def test_quota_counters_reset_at_minute_and_day_boundaries() -> None:
    now = [datetime(2026, 11, 29, 12, 0, 45, tzinfo=UTC)]
    manager = ProviderQuotaManager(clock=lambda: now[0])
    provider = _provider(
        provider="ollama",
        model="local-model",
        tier="T3",
        rpm_limit=1,
        rpd_limit=2,
    )

    assert manager.try_reserve("local", provider)
    now[0] += timedelta(seconds=15)
    minute_reset = manager.snapshot("local", provider)
    assert minute_reset.minute_used == 0
    assert minute_reset.day_used == 1

    assert manager.try_reserve("local", provider)
    now[0] += timedelta(days=1)
    day_reset = manager.snapshot("local", provider)
    assert day_reset.minute_used == 0
    assert day_reset.day_used == 0


def test_optional_quota_configuration_has_conservative_defaults() -> None:
    provider = ProviderConfig(
        provider="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434",
        tier="T3",
        data_classes=["public"],
        enabled=True,
    )

    assert provider.rpm_limit == 60
    assert provider.rpd_limit == 1000
    assert provider.max_tokens_per_request == 4096
    assert provider.last_validated is None
    assert provider.privacy_policy_approved is False


def test_max_tokens_limit_skips_candidate_that_cannot_honor_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ModelsConfig(
        aliases={
            "quota-test": AliasConfig(
                min_tier="T2",
                candidates=["low-cap", "compatible"],
            )
        },
        providers={
            "low-cap": _provider(
                provider="openai",
                model="low-cap-model",
                tier="T1",
                max_tokens_per_request=8,
            ),
            "compatible": _provider(
                provider="ollama",
                model="compatible-model",
                tier="T2",
                max_tokens_per_request=32,
            ),
        },
    )
    completion = Mock(side_effect=_successful_completion)
    monkeypatch.setattr(main.litellm, "completion", completion)
    main.app.dependency_overrides[load_models_config] = lambda: config
    try:
        response = client.post(
            "/v1/chat/completions",
            headers={**AUTH_HEADERS, "X-Data-Class": "public"},
            json={**CHAT_BODY, "max_tokens": 16},
        )
    finally:
        main.app.dependency_overrides.pop(load_models_config, None)

    assert response.status_code == 200
    completion.assert_called_once()
    assert completion.call_args.kwargs["model"] == "ollama/compatible-model"
    assert completion.call_args.kwargs["max_tokens"] == 16


def test_all_eligible_quotas_exhausted_returns_explicit_error_without_downgrade(
    monkeypatch: pytest.MonkeyPatch,
    quota_manager: ProviderQuotaManager,
) -> None:
    eligible = _provider(
        provider="openai",
        model="tier2-model",
        tier="T2",
        rpm_limit=1,
    )
    lower_tier = _provider(
        provider="ollama",
        model="tier3-model",
        tier="T3",
    )
    config = ModelsConfig(
        aliases={
            "quota-test": AliasConfig(
                min_tier="T2",
                candidates=["eligible", "lower"],
            )
        },
        providers={"eligible": eligible, "lower": lower_tier},
    )
    assert quota_manager.try_reserve("eligible", eligible)
    completion = Mock()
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

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "BLOQUEADA_POR_COTA"
    completion.assert_not_called()


def test_health_providers_exposes_current_quota_usage_safely(
    quota_manager: ProviderQuotaManager,
) -> None:
    provider = _provider(
        provider="ollama",
        model="local-model",
        tier="T3",
        rpm_limit=2,
        rpd_limit=10,
    )
    config = ModelsConfig(
        providers={"local": provider},
    )
    assert quota_manager.try_reserve("local", provider)
    main.app.dependency_overrides[load_models_config] = lambda: config
    try:
        response = client.get("/health/providers", headers=AUTH_HEADERS)
    finally:
        main.app.dependency_overrides.pop(load_models_config, None)

    quota = response.json()["providers"][0]["quota"]
    assert response.status_code == 200
    assert quota["requests_per_minute"] == {
        "used": 1,
        "limit": 2,
        "remaining": 1,
    }
    assert quota["requests_per_day"] == {
        "used": 1,
        "limit": 10,
        "remaining": 9,
    }
    assert quota["max_tokens_per_request"] == 4096


def _evaluation_config() -> ModelsConfig:
    return ModelsConfig(
        providers={
            "local": _provider(
                provider="ollama",
                model="evaluation-model",
                tier="T3",
            )
        }
    )


def test_provider_evaluator_reports_json_contract_and_latency() -> None:
    outputs = [
        "PONG",
        '{"ok": true, "value": 1}',
        "def add(a, b):\n    return a + b\nraise RuntimeError('must not run')",
    ]
    completion = Mock(
        side_effect=[
            {"choices": [{"message": {"content": output}}]}
            for output in outputs
        ]
    )
    ticks = iter([0.0, 0.125, 1.0, 1.25, 2.0, 2.5])

    report = evaluate_provider(
        "local",
        _evaluation_config(),
        completion_adapter=completion,
        clock=lambda: next(ticks),
    )

    assert report["checks"]["connectivity_auth"]["passed"] is True
    assert report["checks"]["json_contract"]["passed"] is True
    assert report["checks"]["json_contract"]["latency_ms"] == 250
    assert report["checks"]["code_generation"]["passed"] is True
    assert report["checks"]["code_generation"]["executed"] is False
    assert report["overall_passed"] is True
    assert "must not run" not in json.dumps(report)
    assert completion.call_count == 3
    assert completion.call_args_list[0].kwargs["model"] == (
        "ollama_chat/evaluation-model"
    )
    assert completion.call_args_list[1].kwargs["response_format"] == {
        "type": "json_object"
    }


def test_provider_evaluator_rejects_invalid_json_contract() -> None:
    completion = Mock(
        side_effect=[
            {"choices": [{"message": {"content": "PONG"}}]},
            {"choices": [{"message": {"content": "not-json-secret"}}]},
            {"choices": [{"message": {"content": "def add(a, b): return a + b"}}]},
        ]
    )

    report = evaluate_provider(
        "local",
        _evaluation_config(),
        completion_adapter=completion,
        clock=iter([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]).__next__,
    )

    assert report["checks"]["json_contract"]["passed"] is False
    assert report["checks"]["json_contract"]["valid_json"] is False
    assert report["overall_passed"] is False
    assert "not-json-secret" not in json.dumps(report)
