import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.models_config import AliasConfig, ModelsConfig, ProviderConfig
from app.pipeline.contracts import TaskState
from app.pipeline.supervisor import PipelineSupervisor
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings
from app.telemetry import TelemetryStore
from app.telemetry.store import TelemetryResult

AUTH_HEADERS = {"Authorization": "Bearer ui-dashboard-test-key"}


def _config() -> ModelsConfig:
    return ModelsConfig(
        aliases={
            "raciocinio": AliasConfig(
                min_tier="T1",
                candidates=["groq_missing", "gemini_ready"],
            ),
            "rapido": AliasConfig(
                min_tier="T2",
                candidates=["groq_missing", "gemini_ready"],
            ),
            "local": AliasConfig(
                min_tier="T3",
                candidates=["ollama_local"],
            ),
        },
        providers={
            "groq_missing": ProviderConfig(
                provider="groq",
                model="llama-3.3-70b-versatile",
                base_url="https://api.groq.com/openai/v1",
                api_key_env="GROQ_API_KEY",
                tier="T1",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
                rpm_limit=2,
                rpd_limit=10,
            ),
            "gemini_ready": ProviderConfig(
                provider="gemini",
                model="gemini-3.5-flash-lite",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key_env="GEMINI_API_KEY",
                tier="T1",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
            "ollama_local": ProviderConfig(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public", "internal", "private"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
    )


@pytest.fixture
def dashboard_api(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[tuple[TestClient, PipelineSupervisor, TelemetryStore, ModelsConfig]]:
    monkeypatch.setenv("GATEWAY_API_KEY", "ui-dashboard-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    config = _config()
    store = TelemetryStore(tmp_path / "telemetry.sqlite3", allowed_root=tmp_path)
    supervisor = PipelineSupervisor(tmp_path / "runs")
    monkeypatch.setattr(main, "telemetry_store", store)
    monkeypatch.setattr(
        main,
        "provider_health_registry",
        ProviderHealthRegistry(ResilienceSettings(), sleeper=lambda _: None),
    )
    monkeypatch.setattr(main, "provider_quota_manager", ProviderQuotaManager())
    old_overrides = main.app.dependency_overrides.copy()
    main.app.dependency_overrides[main.load_models_config] = lambda: config
    main.app.dependency_overrides[main.get_pipeline_supervisor] = (
        lambda: supervisor
    )
    yield TestClient(main.app), supervisor, store, config
    main.app.dependency_overrides.clear()
    main.app.dependency_overrides.update(old_overrides)


def _transition_to_waiting(
    supervisor: PipelineSupervisor,
    task_id: str,
) -> str:
    state = supervisor.create_run(task_id)
    for next_state, reason in (
        (TaskState.PLANEJADA, "task_planned"),
        (TaskState.EM_EXECUCAO, "automated_gates_started"),
        (TaskState.EM_VALIDACAO, "automated_gates_passed"),
        (
            TaskState.AGUARDANDO_APROVACAO_HUMANA,
            "gate4_documents_ready_for_human_review",
        ),
    ):
        state = supervisor.transition(
            state.run_id,
            next_state,
            agent="supervisora",
            model=None,
            reason=reason,
            evidence=["dashboard_test_evidence"],
        )
    return state.run_id


def test_ui_and_root_redirect_load_without_exposing_gateway_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "never-render-this-secret"
    monkeypatch.setenv("GATEWAY_API_KEY", secret)
    client = TestClient(main.app)

    ui = client.get("/ui")
    root = client.get("/", follow_redirects=False)

    assert ui.status_code == 200
    assert "text/html" in ui.headers["content-type"]
    assert "localStorage.getItem(STORAGE_KEY)" in ui.text
    assert "localStorage.setItem(STORAGE_KEY, value)" in ui.text
    assert 'sessionStorage.setItem(HUD_SESSION_KEY' in ui.text
    assert "key-settings-form" in ui.text
    assert "/settings/keys/auto-login" in ui.text
    assert 'typeof result.token !== "string"' in ui.text
    assert "syncGatewayToken(result.token)" in ui.text
    assert "syncGatewayToken(value)" in ui.text
    assert "const token = await autoLoginGateway()" in ui.text
    assert 'id="key-provider-open"' in ui.text
    assert 'id="provider-settings-dialog"' in ui.text
    assert 'id="welcome-dialog"' in ui.text
    assert "Groq API Key (Gratuita)" in ui.text
    assert "Gemini API Key (Gratuita)" in ui.text
    assert "SambaNova Cloud API Key (Gratuita)" in ui.text
    assert "Cerebras API Key" not in ui.text
    assert "OpenRouter API Key (Gratuita)" in ui.text
    assert "Ollama Local (Sem Chave)" in ui.text
    assert "/api/settings/keys?reveal=true" in ui.text
    assert "/api/settings/keys/test" in ui.text
    assert 'id="hud-system-telemetry"' in ui.text
    assert 'apiRequest("/system/telemetry")' in ui.text
    assert 'id="rag-index-form"' in ui.text
    assert 'apiRequest("/rag/index"' in ui.text
    assert 'apiRequest("/rag/status")' in ui.text
    assert secret not in ui.text
    assert root.status_code == 307
    assert root.headers["location"] == "/ui"


def test_dashboard_requires_auth_and_returns_sanitized_operational_data(
    dashboard_api: tuple[
        TestClient,
        PipelineSupervisor,
        TelemetryStore,
        ModelsConfig,
    ],
) -> None:
    client, supervisor, store, _ = dashboard_api
    event_id = store.start_event(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        alias="rapido",
        data_class="public",
    )
    store.finish_event(
        event_id,
        TelemetryResult(latency_ms=125, status="success", attempts=1),
    )
    waiting_run = _transition_to_waiting(supervisor, "dashboard-awaiting")
    completed_run = _transition_to_waiting(supervisor, "dashboard-completed")
    supervisor.transition(
        completed_run,
        TaskState.APROVADA,
        agent="human_reviewer",
        model=None,
        reason="human_approved",
        evidence=["human_approval_recorded"],
    )
    failed_run = supervisor.create_run("dashboard-failed")
    supervisor.transition(
        failed_run.run_id,
        TaskState.PLANEJADA,
        agent="supervisora",
        model=None,
        reason="task_planned",
        evidence=["task_scope_available"],
    )
    supervisor.transition(
        failed_run.run_id,
        TaskState.FALHA_REQUER_CORRECAO,
        agent="supervisora",
        model=None,
        reason="gate3_qa_failed",
        evidence=["qa_report_sha256:abc123"],
    )
    for _ in range(3):
        main.provider_health_registry.record_failure(
            "gemini_ready",
            "rate_limited",
        )

    unauthorized = client.get("/api/dashboard/status")
    response = client.get("/api/dashboard/status", headers=AUTH_HEADERS)

    assert unauthorized.status_code == 401
    assert response.status_code == 200, response.text
    payload = response.json()
    providers = {provider["name"]: provider for provider in payload["providers"]}
    assert providers["groq_missing"]["status"] == "disabled"
    assert providers["groq_missing"]["availability"] == "missing_credentials"
    assert providers["gemini_ready"]["status"] == "cooldown"
    assert providers["gemini_ready"]["last_error"] == "rate_limited"
    assert providers["gemini_ready"]["quota"]["requests_per_minute"]["remaining"] == 60
    assert len(payload["recent_telemetry"]) == 1
    event = payload["recent_telemetry"][0]
    assert set(event) == {
        "timestamp",
        "provider",
        "model",
        "alias",
        "data_class",
        "latency_ms",
        "status",
    }
    assert event["provider"] == "gemini"
    assert event["latency_ms"] == 125
    run_summaries = {run["run_id"]: run for run in payload["pipeline_runs"]}
    assert run_summaries[waiting_run]["state"] == "AGUARDANDO_APROVACAO_HUMANA"
    assert run_summaries[completed_run]["state"] == "APROVADA"
    assert run_summaries[failed_run.run_id]["state"] == "FALHA_REQUER_CORRECAO"
    serialized = json.dumps(payload)
    assert "GEMINI_API_KEY" not in serialized
    assert "test-gemini-key" not in serialized
    assert "prompt" not in serialized.casefold()


def test_missing_cloud_key_is_skipped_before_provider_call(
    dashboard_api: tuple[
        TestClient,
        PipelineSupervisor,
        TelemetryStore,
        ModelsConfig,
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _, _ = dashboard_api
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
    monkeypatch.setattr(main.litellm, "completion", completion)

    response = client.post(
        "/v1/chat/completions",
        headers={**AUTH_HEADERS, "X-Data-Class": "public"},
        json={
            "model": "rapido",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["X-Provider-Name"] == "gemini"
    assert response.headers["X-Provider-Model"] == "gemini-3.5-flash-lite"
    assert completion.call_count == 1
    assert completion.call_args.kwargs["model"] == "gemini/gemini-3.5-flash-lite"


def test_dashboard_limits_telemetry_to_latest_twenty(
    dashboard_api: tuple[
        TestClient,
        PipelineSupervisor,
        TelemetryStore,
        ModelsConfig,
    ],
) -> None:
    client, _, store, _ = dashboard_api
    for index in range(25):
        event_id = store.start_event(
            provider="ollama",
            model=f"model-{index}",
            alias="local",
            data_class="private",
        )
        store.finish_event(
            event_id,
            TelemetryResult(latency_ms=index, status="success", attempts=1),
        )

    response = client.get("/api/dashboard/status", headers=AUTH_HEADERS)

    assert response.status_code == 200
    events = response.json()["recent_telemetry"]
    assert len(events) == 20
    assert events[0]["model"] == "model-24"
    assert events[-1]["model"] == "model-5"
