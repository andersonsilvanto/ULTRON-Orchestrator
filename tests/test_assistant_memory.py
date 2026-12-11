import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.assistant.contracts import (
    AssistantChatRequest,
    MemoryFact,
    SessionMessage,
)
from app.assistant.memory import (
    ApprovedFactsStore,
    AssistantMemoryStore,
)
from app.assistant.service import AssistantService, AssistantServiceError
from app.main import app, get_assistant_service
from app.models_config import AliasConfig, ModelsConfig, ProviderConfig, RagConfig
from app.pipeline.contracts import PipelineRunResponse, TaskSpec, TaskState
from app.pipeline.supervisor import PipelineSupervisor
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings
from rag.local_rag import OllamaEmbeddingError
from tools import windows_actions

AUTH_HEADERS = {"Authorization": "Bearer assistant-test-key"}


def _config() -> ModelsConfig:
    return ModelsConfig(
        aliases={
            "rapido": AliasConfig(min_tier="T2", candidates=["cloud"]),
            "local": AliasConfig(min_tier="T3", candidates=["ollama"]),
            "assistente": AliasConfig(
                min_tier="T3",
                candidates=["ollama", "cloud"],
            ),
            "jarvis": AliasConfig(
                min_tier="T3",
                candidates=["ollama", "cloud"],
            ),
        },
        providers={
            "cloud": ProviderConfig(
                provider="groq",
                model="test-cloud-model",
                base_url="https://api.example.test/v1",
                api_key_env="ASSISTANT_TEST_CLOUD_KEY",
                tier="T1",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
                max_tokens_per_request=2048,
            ),
            "ollama": ProviderConfig(
                provider="ollama",
                model="test-local-model",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public", "internal", "private"],
                enabled=True,
                privacy_policy_approved=True,
                max_tokens_per_request=2048,
            ),
        },
    )


def _tool_call(name: str, arguments: dict[str, object], index: int) -> dict:
    return {
        "id": f"call-{index}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def _response(content: str | None, tool_calls: list[dict] | None = None) -> dict:
    message: dict[str, object] = {
        "role": "assistant",
        "content": content,
    }
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


@pytest.fixture
def assistant_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, object]:
    monkeypatch.setenv("GATEWAY_API_KEY", "assistant-test-key")
    monkeypatch.setenv("ASSISTANT_TEST_CLOUD_KEY", "configured-test-key")
    memory = AssistantMemoryStore(
        tmp_path / "assistant_memory.sqlite3",
        allowed_root=tmp_path,
    )
    facts = ApprovedFactsStore(
        tmp_path / ".context" / "memory" / "facts.json",
        allowed_root=tmp_path,
    )
    project_context = tmp_path / ".context" / "activeContext.md"
    project_context.parent.mkdir(parents=True)
    project_context.write_text("Safe project summary.", encoding="utf-8")
    health = ProviderHealthRegistry(
        ResilienceSettings(
            backoff_base_seconds=0.01,
            backoff_max_seconds=0.02,
        ),
        sleeper=lambda _: None,
        jitter=lambda low, high: low,
    )
    supervisor = PipelineSupervisor(state_dir=tmp_path / "runs")
    return {
        "config": _config(),
        "memory": memory,
        "facts": facts,
        "health": health,
        "quota": ProviderQuotaManager(),
        "supervisor": supervisor,
        "root": tmp_path,
    }


def _service(
    setup: dict[str, object],
    adapter: Mock,
) -> AssistantService:
    return AssistantService(
        setup["config"],
        setup["health"],
        setup["quota"],
        setup["memory"],
        setup["facts"],
        setup["supervisor"],
        completion_adapter=adapter,
    )


def test_assistant_continues_session_across_turns(
    assistant_setup: dict[str, object],
) -> None:
    adapter = Mock(
        side_effect=[
            _response("First answer."),
            _response("Second answer."),
        ]
    )
    service = _service(assistant_setup, adapter)

    first = service.chat(
        AssistantChatRequest(
            session_id="shared-session",
            message="First question",
            alias="rapido",
            data_class="public",
        )
    )
    second = service.chat(
        AssistantChatRequest(
            session_id="shared-session",
            message="Follow-up",
            alias="rapido",
            data_class="public",
        )
    )

    assert first.message == "First answer."
    assert [message.role for message in second.history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    second_messages = adapter.call_args_list[1].kwargs["messages"]
    assert [message["content"] for message in second_messages[-3:]] == [
        "First question",
        "First answer.",
        "Follow-up",
    ]


def test_memory_window_and_retention_are_enforced(tmp_path: Path) -> None:
    memory = AssistantMemoryStore(
        tmp_path / "assistant_memory.sqlite3",
        allowed_root=tmp_path,
        window_size=2,
        retention_days=30,
    )
    memory.add_message(
        SessionMessage(
            session_id="window-session",
            role="user",
            content="expired message",
            data_class="public",
            timestamp=datetime.now(UTC) - timedelta(days=31),
        )
    )
    for content in ("first recent", "second recent", "third recent"):
        memory.add_message(
            SessionMessage(
                session_id="window-session",
                role="user",
                content=content,
                data_class="public",
            )
        )

    assert [
        message.content
        for message in memory.list_recent_messages("window-session")
    ] == ["second recent", "third recent"]
    assert memory.purge_expired() == 1
    assert [
        message.content
        for message in memory.list_recent_messages("window-session")
    ] == ["second recent", "third recent"]


def test_memory_adds_tool_call_id_column_to_existing_database(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "assistant_memory.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE assistant_messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                data_class TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                provider_used TEXT
            )
            """
        )
    memory = AssistantMemoryStore(database_path, allowed_root=tmp_path)

    memory.add_message(
        SessionMessage(
            session_id="migrated-tool-session",
            role="tool",
            content='{"ok":true}',
            data_class="public",
            tool_call_id="call-migrated",
        )
    )

    assert memory.list_recent_messages("migrated-tool-session")[0].tool_call_id == (
        "call-migrated"
    )


def test_memory_facts_redact_common_secret_assignments(
    assistant_setup: dict[str, object],
) -> None:
    facts: ApprovedFactsStore = assistant_setup["facts"]  # type: ignore[assignment]
    saved = facts.save_fact(
        MemoryFact(
            fact_id="sanitized-fact",
            category="technical",
            key="cloud_key",
            value="api_key=private-example-value",
            data_class="internal",
        )
    )

    assert saved.value == "[REDACTED]"
    assert "private-example-value" not in (
        assistant_setup["root"] / ".context" / "memory" / "facts.json"
    ).read_text(encoding="utf-8")


def test_private_session_never_uses_cloud_and_fails_closed_without_ollama(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facts: ApprovedFactsStore = assistant_setup["facts"]  # type: ignore[assignment]
    facts.save_fact(
        MemoryFact(
            fact_id="private-note",
            category="preference",
            key="private",
            value="private fact",
            data_class="private",
        )
    )
    adapter = Mock(
        side_effect=[
            _response("Local answer."),
            _response("Still local."),
        ]
    )
    service = _service(assistant_setup, adapter)

    first = service.chat(
        AssistantChatRequest(
            session_id="private-session",
            message="private message",
            alias="rapido",
            data_class="private",
        )
    )
    second = service.chat(
        AssistantChatRequest(
            session_id="private-session",
            message="next turn",
            alias="rapido",
            data_class="public",
        )
    )

    assert first.alias == second.alias == "local"
    assert all(
        call.kwargs["model"] == "ollama_chat/test-local-model"
        for call in adapter.call_args_list
    )
    assert "private fact" in adapter.call_args_list[0].kwargs["messages"][1]["content"]

    no_ollama_config = _config()
    no_ollama_config.providers["ollama"].enabled = False
    monkeypatch.setattr(service, "config", no_ollama_config)
    cloud_adapter = Mock()
    no_local_service = AssistantService(
        no_ollama_config,
        assistant_setup["health"],
        assistant_setup["quota"],
        assistant_setup["memory"],
        facts,
        assistant_setup["supervisor"],
        completion_adapter=cloud_adapter,
    )
    with pytest.raises(HTTPException) as error:
        no_local_service.chat(
            AssistantChatRequest(
                session_id="new-private-session",
                message="private",
                alias="rapido",
                data_class="private",
            )
        )
    assert error.value.status_code == 503
    cloud_adapter.assert_not_called()

    unavailable_health = ProviderHealthRegistry(
        ResilienceSettings(
            max_attempts=2,
            failure_threshold=3,
            backoff_base_seconds=0.01,
            backoff_max_seconds=0.02,
        ),
        sleeper=lambda _: None,
        jitter=lambda low, high: low,
    )
    unavailable_adapter = Mock(side_effect=ConnectionError("offline"))
    unavailable_service = AssistantService(
        _config(),
        unavailable_health,
        ProviderQuotaManager(),
        assistant_setup["memory"],
        facts,
        assistant_setup["supervisor"],
        completion_adapter=unavailable_adapter,
    )
    with pytest.raises(AssistantServiceError) as unavailable:
        unavailable_service.chat(
            AssistantChatRequest(
                session_id="unavailable-private-session",
                message="private",
                alias="rapido",
                data_class="private",
            )
        )
    assert unavailable.value.status_code == 503
    assert unavailable_adapter.call_count == 2
    assert all(
        call.kwargs["model"] == "ollama_chat/test-local-model"
        for call in unavailable_adapter.call_args_list
    )


def test_private_facts_are_not_injected_into_cloud_context(
    assistant_setup: dict[str, object],
) -> None:
    facts: ApprovedFactsStore = assistant_setup["facts"]  # type: ignore[assignment]
    facts.save_fact(
        MemoryFact(
            fact_id="hidden-private",
            category="technical",
            key="private-code",
            value="private-only marker",
            data_class="private",
        )
    )
    adapter = Mock(return_value=_response("Cloud answer."))
    service = _service(assistant_setup, adapter)

    service.chat(
        AssistantChatRequest(
            session_id="public-session",
            message="public request",
            alias="rapido",
            data_class="public",
        )
    )

    assert adapter.call_args.kwargs["model"] == "groq/test-cloud-model"
    assert "private-only marker" not in json.dumps(
        adapter.call_args.kwargs["messages"]
    )


def test_read_tools_execute_automatically_and_return_safe_results(
    assistant_setup: dict[str, object],
) -> None:
    calls = [
        _tool_call("get_system_datetime", {}, 1),
        _tool_call("get_providers_status", {}, 2),
        _tool_call("get_project_context", {}, 3),
    ]
    adapter = Mock(
        side_effect=[
            _response(None, calls),
            _response("Read tools completed."),
        ]
    )
    service = _service(assistant_setup, adapter)

    response = service.chat(
        AssistantChatRequest(
            session_id="read-tools-session",
            message="Check current status.",
            alias="assistente",
            data_class="internal",
        )
    )

    assert [tool.tool_name for tool in response.tools_executed] == [
        "get_system_datetime",
        "get_providers_status",
        "get_project_context",
    ]
    assert all(tool.status == "EXECUTADA" for tool in response.tools_executed)
    providers = response.tools_executed[1].result["providers"]
    assert providers[0]["rpm_remaining"] == 60
    assert "api_key" not in json.dumps(providers).lower()
    assert response.tools_executed[2].result["project_context"] == (
        "Safe project summary."
    )


def test_registered_tool_call_sends_registry_schemas_and_persists_call_id(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(windows_actions.webbrowser, "open", open_browser)
    adapter = Mock(
        side_effect=[
            _response(
                None,
                [_tool_call("open_url", {"url": "https://github.com/"}, 1)],
            ),
            _response("Opened the approved site."),
        ]
    )
    service = _service(assistant_setup, adapter)

    response = service.chat(
        AssistantChatRequest(
            session_id="registered-tool-session",
            message="Open GitHub.",
            alias="rapido",
            data_class="public",
        )
    )

    sent_tools = adapter.call_args_list[0].kwargs["tools"]
    assert "open_url" in {item["function"]["name"] for item in sent_tools}
    follow_up_messages = adapter.call_args_list[1].kwargs["messages"]
    assert follow_up_messages[-2]["role"] == "assistant"
    assert follow_up_messages[-2]["tool_calls"][0]["id"] == "call-1"
    assert follow_up_messages[-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": (
            '{"tool_name":"open_url","status":"EXECUTADA",'
            '"result":{"opened":true}}'
        ),
    }
    tool_history = [
        item for item in response.history if item.role == "tool"
    ]
    assert len(tool_history) == 1
    assert tool_history[0].tool_call_id == "call-1"
    assert response.message == "Opened the approved site."
    open_browser.assert_called_once_with("https://github.com/")


def test_external_url_tool_is_blocked_for_non_public_sessions(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(windows_actions.webbrowser, "open", open_browser)
    adapter = Mock(
        side_effect=[
            _response(
                None,
                [_tool_call("open_url", {"url": "https://github.com/"}, 1)],
            ),
            _response("External browsing was blocked."),
        ]
    )
    service = _service(assistant_setup, adapter)

    response = service.chat(
        AssistantChatRequest(
            session_id="internal-external-url-session",
            message="Open GitHub.",
            alias="assistente",
            data_class="internal",
        )
    )

    sent_tool_names = {
        item["function"]["name"]
        for item in adapter.call_args_list[0].kwargs["tools"]
    }
    assert "open_url" not in sent_tool_names
    assert response.tools_executed[0].status == "ERRO"
    assert "unavailable for internal or private sessions" in (
        response.tools_executed[0].result["message"]
    )
    open_browser.assert_not_called()


def test_tool_call_loop_stops_after_three_executions(
    assistant_setup: dict[str, object],
) -> None:
    adapter = Mock(
        side_effect=[
            _response(None, [_tool_call("get_system_datetime", {}, 1)]),
            _response(None, [_tool_call("get_system_datetime", {}, 2)]),
            _response(None, [_tool_call("get_system_datetime", {}, 3)]),
            _response(None, [_tool_call("get_system_datetime", {}, 4)]),
            _response("The tool-call limit was reached."),
        ]
    )
    service = _service(assistant_setup, adapter)
    execute_read = Mock(return_value={"time": "10:00"})
    service.tools.execute_read = execute_read

    response = service.chat(
        AssistantChatRequest(
            session_id="tool-call-limit-session",
            message="Check the time repeatedly.",
            alias="assistente",
            data_class="internal",
        )
    )

    assert execute_read.call_count == 3
    assert adapter.call_count == 5
    assert len(response.tools_executed) == 4
    assert response.tools_executed[-1].status == "ERRO"
    assert response.message == "The tool-call limit was reached."
    assert "tools" not in adapter.call_args.kwargs


def test_execution_status_endpoint_reports_tool_in_progress(
    assistant_setup: dict[str, object],
) -> None:
    started = threading.Event()
    release = threading.Event()
    service = _service(
        assistant_setup,
        Mock(
            side_effect=[
                _response(None, [_tool_call("get_system_datetime", {}, 1)]),
                _response("Done."),
            ]
        ),
    )

    def wait_for_tool(
        name: str,
        arguments: dict[str, object],
        *,
        data_class: str,
    ) -> dict[str, str]:
        del name, arguments, data_class
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("The test did not release the tool.")
        return {"result": "complete"}

    service.tools.execute_read = wait_for_tool
    app.dependency_overrides[get_assistant_service] = lambda: service
    client = TestClient(app)
    worker = threading.Thread(
        target=service.chat,
        args=(
            AssistantChatRequest(
                session_id="tool-status-session",
                message="Run a local tool.",
                alias="assistente",
                data_class="internal",
            ),
        ),
    )
    try:
        worker.start()
        assert started.wait(timeout=5)
        status_response = client.get(
            "/api/assistant/status/tool-status-session",
            headers=AUTH_HEADERS,
        )
    finally:
        release.set()
        worker.join(timeout=5)
        app.dependency_overrides.pop(get_assistant_service, None)

    assert not worker.is_alive()
    assert status_response.status_code == 200
    assert status_response.json() == {
        "session_id": "tool-status-session",
        "status": "EXECUTING_TOOL",
        "tool_name": "get_system_datetime",
    }
    assert service.get_execution_status("tool-status-session").status == "IDLE"


def test_execution_status_reports_searching_local_memory(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    adapter = Mock(
        side_effect=[
            _response(
                None,
                [_tool_call("search_local_knowledge", {"query": "architecture"}, 1)],
            ),
            _response("The local project uses a modular architecture."),
        ]
    )
    service = _service(assistant_setup, adapter)

    def wait_for_search(
        name: str,
        arguments: dict[str, object],
    ) -> dict[str, object]:
        assert name == "search_local_knowledge"
        assert arguments == {"query": "architecture"}
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("The test did not release the local search.")
        return {
            "status": "success",
            "output": [
                {
                    "text": "The local project uses a modular architecture.",
                    "source_path": "README.md",
                }
            ],
            "error": None,
        }

    monkeypatch.setattr("app.assistant.service.execute_tool", wait_for_search)
    worker = threading.Thread(
        target=service.chat,
        args=(
            AssistantChatRequest(
                session_id="search-memory-status-session",
                message="How is the local project architecture structured?",
                alias="assistente",
                data_class="internal",
            ),
        ),
    )
    try:
        worker.start()
        assert started.wait(timeout=5)
        assert (
            service.get_execution_status("search-memory-status-session").status
            == "SEARCHING_MEMORY"
        )
    finally:
        release.set()
        worker.join(timeout=5)

    assert not worker.is_alive()
    assert (
        "search_local_knowledge before answering"
        in adapter.call_args_list[0].kwargs["messages"][0]["content"]
    )
    assert service.get_execution_status("search-memory-status-session").status == "IDLE"


def test_memory_write_waits_for_explicit_http_confirmation(
    assistant_setup: dict[str, object],
) -> None:
    adapter = Mock(
        side_effect=[
            _response(
                None,
                [
                    _tool_call(
                        "save_memory_fact",
                        {
                            "category": "preference",
                            "key": "response_style",
                            "value": "Direct answers",
                            "data_class": "internal",
                        },
                        1,
                    )
                ],
            ),
            _response("I will save that after your confirmation."),
            _response(
                None,
                [
                    _tool_call(
                        "save_memory_fact",
                        {
                            "category": "routine",
                            "key": "work_hours",
                            "value": "Morning",
                            "data_class": "public",
                        },
                        2,
                    )
                ],
            ),
            _response("I will not save that without approval."),
        ]
    )
    service = _service(assistant_setup, adapter)
    app.dependency_overrides[get_assistant_service] = lambda: service
    client = TestClient(app)
    try:
        chat = client.post(
            "/api/assistant/chat",
            headers=AUTH_HEADERS,
            json={
                "session_id": "approval-session",
                "message": "Remember that I prefer direct answers.",
                "alias": "rapido",
                "data_class": "public",
            },
        )
        assert chat.status_code == 200
        pending = chat.json()["pending_actions"][0]
        assert pending["status"] == "AGUARDANDO_APROVACAO_HUMANA"
        assert assistant_setup["facts"].list_facts() == []

        unauthenticated = client.post(
            f"/api/assistant/actions/{pending['action_id']}/confirm",
            json={"approved": True},
        )
        assert unauthenticated.status_code == 401

        confirmed = client.post(
            f"/api/assistant/actions/{pending['action_id']}/confirm",
            headers=AUTH_HEADERS,
            json={"approved": True},
        )
        assert confirmed.status_code == 200
        assert confirmed.json()["action"]["status"] == "EXECUTADA"
        assert confirmed.json()["saved_fact"]["approved"] is True
        assert assistant_setup["facts"].list_facts()[0].key == "response_style"

        rejected_chat = client.post(
            "/api/assistant/chat",
            headers=AUTH_HEADERS,
            json={
                "session_id": "rejection-session",
                "message": "Remember my working hours.",
                "alias": "rapido",
                "data_class": "public",
            },
        )
        rejected_action_id = rejected_chat.json()["pending_actions"][0]["action_id"]
        rejected = client.post(
            f"/api/assistant/actions/{rejected_action_id}/confirm",
            headers=AUTH_HEADERS,
            json={"approved": False},
        )
        assert rejected.status_code == 200
        assert rejected.json()["action"]["status"] == "REJEITADA"
        assert len(assistant_setup["facts"].list_facts()) == 1

        duplicate = client.post(
            f"/api/assistant/actions/{pending['action_id']}/confirm",
            headers=AUTH_HEADERS,
            json={"approved": True},
        )
        assert duplicate.status_code == 409
    finally:
        app.dependency_overrides.pop(get_assistant_service, None)


def test_pipeline_task_is_not_started_until_explicit_confirmation(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = assistant_setup["config"]
    config.aliases["assistente"] = AliasConfig(
        min_tier="T3",
        candidates=["gemini_flash"],
    )
    config.providers["gemini_flash"] = ProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="ASSISTANT_TEST_GEMINI_KEY",
        tier="T1",
        data_classes=["public", "internal"],
        enabled=True,
        privacy_policy_approved=True,
    )
    config.providers["ollama"].enabled = False
    monkeypatch.setenv("ASSISTANT_TEST_GEMINI_KEY", "assistant-gemini-test-key")
    adapter = Mock(
        side_effect=[
            _response(
                None,
                [
                    _tool_call(
                        "create_pipeline_task",
                        {
                            "objective": "Review the assistant module",
                            "allowed_files": ["app/assistant/service.py"],
                            "data_class": "public",
                            "min_tier": "T2",
                        },
                        1,
                    )
                ],
            ),
            _response("The task is awaiting approval."),
        ]
    )
    pipeline_executor = Mock(
        return_value=PipelineRunResponse(
            run_id="assistant-test-run",
            state=TaskState.FALHA_REQUER_CORRECAO,
        )
    )
    service = AssistantService(
        config,
        assistant_setup["health"],
        assistant_setup["quota"],
        assistant_setup["memory"],
        assistant_setup["facts"],
        assistant_setup["supervisor"],
        completion_adapter=adapter,
        pipeline_executor=pipeline_executor,
    )

    response = service.chat(
        AssistantChatRequest(
            session_id="pipeline-action-session",
            message="Prepare a pipeline task to review the assistant.",
            alias="assistente",
            data_class="internal",
        )
    )
    action = response.pending_actions[0]
    assert action.status == "AGUARDANDO_APROVACAO_HUMANA"
    assert response.provider_used == "gemini"
    assert adapter.call_args_list[0].kwargs["model"] == "gemini/gemini-3.5-flash-lite"
    assert "create_pipeline_task" in {
        item["function"]["name"]
        for item in adapter.call_args_list[0].kwargs["tools"]
    }
    pipeline_executor.assert_not_called()

    confirmed = service.confirm_action(action.action_id, approved=True)

    assert confirmed.pipeline_run is not None
    assert confirmed.pipeline_run.run_id == "assistant-test-run"
    pipeline_executor.assert_called_once()
    task = pipeline_executor.call_args.args[0]
    assert isinstance(task, TaskSpec)
    assert task.allowed_files == ["app/assistant/service.py"]


def test_assistant_error_includes_sanitized_provider_cause(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = assistant_setup["config"]
    config.aliases["assistente"] = AliasConfig(
        min_tier="T3",
        candidates=["gemini_flash"],
    )
    config.providers["gemini_flash"] = ProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="ASSISTANT_TEST_GEMINI_KEY",
        tier="T1",
        data_classes=["public", "internal"],
        enabled=True,
        privacy_policy_approved=True,
    )
    config.providers["ollama"].enabled = False
    api_key = "assistant-gemini-secret"
    monkeypatch.setenv("ASSISTANT_TEST_GEMINI_KEY", api_key)
    provider_error = ConnectionError(
        f"Gemini backend overloaded; api_key={api_key}"
    )
    provider_error.status_code = 500
    service = _service(
        {**assistant_setup, "config": config},
        Mock(side_effect=provider_error),
    )
    app.dependency_overrides[get_assistant_service] = lambda: service
    client = TestClient(app)

    try:
        response = client.post(
            "/api/assistant/chat",
            headers=AUTH_HEADERS,
            json={
                "session_id": "gemini-error-session",
                "message": "Respond briefly.",
                "alias": "assistente",
                "data_class": "internal",
            },
        )
    finally:
        app.dependency_overrides.pop(get_assistant_service, None)

    assert response.status_code == 503
    assert "server_error" in response.text
    assert "Gemini backend overloaded" in response.text
    assert api_key not in response.text
    assert "Gemini backend overloaded" in caplog.text
    assert api_key not in caplog.text


def test_session_endpoint_is_authenticated_and_returns_sanitized_history(
    assistant_setup: dict[str, object],
) -> None:
    memory: AssistantMemoryStore = assistant_setup["memory"]  # type: ignore[assignment]
    memory.add_message(
        SessionMessage(
            session_id="history-session",
            role="user",
            content="api_key=secret-value",
            data_class="public",
        )
    )
    service = _service(assistant_setup, Mock())
    app.dependency_overrides[get_assistant_service] = lambda: service
    client = TestClient(app)
    try:
        denied = client.get("/api/assistant/sessions/history-session")
        allowed = client.get(
            "/api/assistant/sessions/history-session",
            headers=AUTH_HEADERS,
        )
    finally:
        app.dependency_overrides.pop(get_assistant_service, None)

    assert denied.status_code == 401
    assert allowed.status_code == 200
    assert "secret-value" not in allowed.text


def test_chat_continues_without_context_when_local_ollama_is_offline(
    assistant_setup: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = assistant_setup["config"]
    assistant_setup["config"] = config.model_copy(
        update={"rag": RagConfig(enabled=True)}
    )

    class OfflineRAG:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def search(self, _query: str, *, top_k: int) -> list[dict[str, object]]:
            assert top_k == 4
            raise OllamaEmbeddingError("Ollama is offline.")

    monkeypatch.setattr("app.assistant.service.LocalRAG", OfflineRAG)
    adapter = Mock(return_value=_response("Normal response without local context."))
    service = _service(assistant_setup, adapter)

    result = service.chat(
        AssistantChatRequest(
            session_id="rag-offline-session",
            message="How is this project structured?",
            alias="rapido",
            data_class="public",
        )
    )

    assert result.message == "Normal response without local context."
    call = adapter.call_args
    assert "Local RAG context for this turn is unavailable" in "\n".join(
        message["content"]
        for message in call.kwargs["messages"]
        if message["role"] == "system"
    )
    tool_names = {tool["function"]["name"] for tool in call.kwargs["tools"]}
    assert "search_local_knowledge" not in tool_names
