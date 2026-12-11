import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import litellm
import pytest
from fastapi.testclient import TestClient

from app import main
from app.models_config import (
    AliasConfig,
    ModelsConfig,
    ProviderConfig,
    load_models_config,
)
from app.pipeline.contracts import (
    ProjectSpec,
    TaskSpec,
    TaskState,
)
from app.pipeline.gate2_coder import execute_gate2
from app.pipeline.supervisor import PipelineSupervisor
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings

AUTH_HEADERS = {"Authorization": "Bearer test-gateway-key"}
client = TestClient(main.app)


def _config(
    *,
    private_providers: bool = False,
) -> ModelsConfig:
    allowed_classes = ["public", "internal", "private"] if private_providers else [
        "public",
        "internal",
    ]
    return ModelsConfig(
        aliases={
            "raciocinio": AliasConfig(
                min_tier="T1",
                candidates=["architect"],
            ),
            "rapido": AliasConfig(
                min_tier="T3" if private_providers else "T2",
                candidates=["coder", "local", "cloud"],
            ),
        },
        providers={
            "architect": ProviderConfig(
                provider="openai",
                model="architect-model",
                base_url="https://architect.invalid",
                tier="T1",
                data_classes=allowed_classes,
                enabled=True,
                privacy_policy_approved=True,
            ),
            "coder": ProviderConfig(
                provider="openai",
                model="coder-model",
                base_url="https://coder.invalid",
                tier="T2",
                data_classes=allowed_classes,
                enabled=True,
                privacy_policy_approved=True,
            ),
            "local": ProviderConfig(
                provider="ollama",
                model="local-model",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["private"] if private_providers else ["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
            "cloud": ProviderConfig(
                provider="openai",
                model="cloud-model",
                base_url="https://cloud.invalid",
                tier="T1",
                data_classes=["private"] if private_providers else ["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
    )


def _spec_response(files: list[str]) -> dict[str, Any]:
    content = json.dumps(
        {
            "technical_objective": "Implement the accepted code task",
            "files_involved": files,
            "input_contracts": ["TaskSpec", "ProjectSpec"],
            "output_contracts": ["CodeProposal"],
            "acceptance_criteria": ["Reviewable unified diffs are returned"],
            "risks": [],
            "open_questions": [],
            "functions": [],
        }
    )
    return {"choices": [{"message": {"content": content}}]}


def _code_response(changes: list[dict[str, str]]) -> dict[str, Any]:
    content = json.dumps(
        {
            "summary": "Prepare a reviewable implementation",
            "changes": changes,
            "test_notes": ["Review the diff before applying it"],
        }
    )
    return {"choices": [{"message": {"content": content}}]}


@pytest.fixture(autouse=True)
def isolate_pipeline_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway-key")
    monkeypatch.setattr(
        main,
        "provider_health_registry",
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: low,
        ),
    )
    monkeypatch.setattr(main, "provider_quota_manager", ProviderQuotaManager())
    original_overrides = main.app.dependency_overrides.copy()
    main.app.dependency_overrides[load_models_config] = lambda: _config()
    main.app.dependency_overrides[main.get_pipeline_supervisor] = lambda: (
        PipelineSupervisor(tmp_path / "runs")
    )
    yield
    main.app.dependency_overrides.clear()
    main.app.dependency_overrides.update(original_overrides)


def test_pipeline_runs_both_gates_and_returns_diffs_without_writing_files(
    tmp_path: Path,
) -> None:
    current_file = tmp_path / "src" / "current.py"
    current_file.parent.mkdir()
    current_file.write_text("before = True\n", encoding="utf-8")
    new_file = tmp_path / "src" / "new.py"
    original_completion = Mock(return_value=_spec_response(["src/current.py", "src/new.py"]))
    coder_completion = Mock(
        return_value=_code_response(
            [
                {
                    "file_path": "src/current.py",
                    "action": "modify",
                    "content": "after = True\n",
                    "rationale": "Update the existing behavior",
                },
                {
                    "file_path": "src\\new.py",
                    "action": "create",
                    "content": "created = True\n",
                    "rationale": "Add the scoped module",
                },
            ]
        )
    )
    supervisor = PipelineSupervisor(tmp_path / "runs")

    response = supervisor.run_initial_pipeline(
        TaskSpec(
            task_id="scoped-run",
            objective="Implement a change without applying it",
            allowed_files=["src/current.py", "src/new.py"],
            data_class="public",
        ),
        _config(),
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: low,
        ),
        ProviderQuotaManager(),
        workspace_root=tmp_path,
        gate1_completion_adapter=original_completion,
        gate2_completion_adapter=coder_completion,
    )

    assert response.state is TaskState.AGUARDANDO_APROVACAO_HUMANA
    assert response.project_spec is not None
    assert response.qa_report is not None
    assert response.qa_report.passed is True
    assert response.qa_report.execution_mode == "static_only"
    assert response.documentation_status == "pending_human_approval"
    assert [item.doc_type for item in response.documentation_proposals] == [
        "technical_4a",
        "final_4b",
    ]
    assert len(response.diffs) == 2
    assert "--- a/src/current.py" in response.diffs[0]
    assert "+++ b/src/new.py" in response.diffs[1]
    assert current_file.read_text(encoding="utf-8") == "before = True\n"
    assert not new_file.exists()
    assert not (tmp_path / "outside.py").exists()
    assert original_completion.call_count == 1
    assert coder_completion.call_count == 1
    persisted = (tmp_path / "runs" / f"{response.run_id}.json").read_text(
        encoding="utf-8"
    )
    diff_hash = hashlib.sha256("\n".join(response.diffs).encode("utf-8")).hexdigest()
    assert f"unified_diff_sha256:{diff_hash}" in persisted
    assert "after = True" not in persisted
    assert "created = True" not in persisted


@pytest.mark.parametrize(
    ("path_case", "expected_diagnostic"),
    [
        ("relative_outside", "proposal_outside_allowed_files"),
        ("traversal", "path_traversal_rejected"),
        ("absolute_outside", "path_outside_workspace"),
    ],
)
def test_gate2_rejects_out_of_scope_and_traversal_paths(
    path_case: str,
    expected_diagnostic: str,
    tmp_path: Path,
) -> None:
    proposed_path = {
        "relative_outside": "outside.py",
        "traversal": "../outside.py",
        "absolute_outside": str(tmp_path.parent / f"{tmp_path.name}-outside.py"),
    }[path_case]
    supervisor = PipelineSupervisor(tmp_path / "runs")
    completion = Mock(
        return_value=_code_response(
            [
                {
                    "file_path": proposed_path,
                    "action": "create",
                    "content": "not_written = True\n",
                    "rationale": "Must be rejected",
                }
            ]
        )
    )
    task = TaskSpec(
        task_id="scope-rejection",
        objective="Reject paths outside the allowlist",
        allowed_files=["src/allowed.py"],
        data_class="public",
    )
    run = supervisor.create_run(task.task_id)
    run = supervisor.transition(
        run.run_id,
        TaskState.PLANEJADA,
        agent="supervisora",
        model=None,
        reason="task_planned",
        evidence=["task_scope_available"],
    )
    run = supervisor.transition(
        run.run_id,
        TaskState.EM_EXECUCAO,
        agent="arquiteto",
        model=None,
        reason="gate1_started",
        evidence=["task_spec_available"],
    )
    run = supervisor.transition(
        run.run_id,
        TaskState.EM_VALIDACAO,
        agent="supervisora",
        model="architect-model",
        reason="project_spec_validated",
        evidence=["project_spec_schema_validated"],
    )

    result = execute_gate2(
        task,
        ProjectSpec(
            technical_objective="Implement scoped changes",
            files_involved=["src/allowed.py"],
            acceptance_criteria=["No out-of-scope changes are proposed"],
        ),
        _config(),
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: low,
        ),
        ProviderQuotaManager(),
        supervisor,
        run.run_id,
        workspace_root=tmp_path,
        completion_adapter=completion,
    )

    assert result.run_state.state is TaskState.REPROVADA
    assert result.diffs == ()
    assert result.diagnostics == (expected_diagnostic,)
    assert completion.call_count == 1
    assert not (tmp_path / "outside.py").exists()


def test_private_gate2_never_falls_back_to_cloud_when_ollama_is_unavailable(
    tmp_path: Path,
) -> None:
    task = TaskSpec(
        task_id="private-gate2",
        objective="Keep private source local",
        allowed_files=["src/private.py"],
        data_class="private",
        min_tier="T3",
    )
    supervisor = PipelineSupervisor(tmp_path / "runs")
    run = supervisor.create_run(task.task_id)
    run = supervisor.transition(
        run.run_id,
        TaskState.PLANEJADA,
        agent="supervisora",
        model=None,
        reason="task_planned",
        evidence=["task_scope_available"],
    )
    run = supervisor.transition(
        run.run_id,
        TaskState.EM_EXECUCAO,
        agent="arquiteto",
        model=None,
        reason="gate1_started",
        evidence=["task_spec_available"],
    )
    run = supervisor.transition(
        run.run_id,
        TaskState.EM_VALIDACAO,
        agent="supervisora",
        model="architect-model",
        reason="project_spec_validated",
        evidence=["project_spec_schema_validated"],
    )
    unavailable = litellm.exceptions.APIConnectionError(
        message="local Ollama unavailable",
        llm_provider="ollama",
        model="local-model",
    )
    completion = Mock(side_effect=unavailable)

    result = execute_gate2(
        task,
        ProjectSpec(
            technical_objective="Implement private code safely",
            files_involved=["src/private.py"],
            acceptance_criteria=["No private content leaves the machine"],
        ),
        _config(private_providers=True),
        ProviderHealthRegistry(
            ResilienceSettings(max_attempts=3),
            sleeper=lambda _: None,
            jitter=lambda low, high: low,
        ),
        ProviderQuotaManager(),
        supervisor,
        run.run_id,
        workspace_root=tmp_path,
        completion_adapter=completion,
    )

    assert result.run_state.state is TaskState.FALHA_REQUER_CORRECAO
    assert completion.call_count == 3
    assert all(
        call.kwargs["model"] == "ollama/local-model"
        for call in completion.call_args_list
    )


def test_pipeline_endpoint_requires_auth_and_accepts_valid_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main.app.dependency_overrides[load_models_config] = lambda: _config()
    relative_path = f"tests/pipeline-endpoint-{uuid4().hex}.py"
    target_path = main.PROJECT_ROOT / relative_path
    completion = Mock(
        side_effect=[
            _spec_response([relative_path]),
            _code_response(
                [
                    {
                        "file_path": relative_path,
                        "action": "create",
                        "content": "endpoint_dry_run = True\n",
                        "rationale": "Return a reviewable diff",
                    }
                ]
            ),
        ]
    )
    monkeypatch.setattr(main.litellm, "completion", completion)
    payload = {
        "task_spec": {
            "task_id": "endpoint-run",
            "objective": "Verify protected pipeline endpoint",
            "allowed_files": [relative_path],
            "data_class": "public",
        }
    }

    unauthorized = client.post("/pipeline/run", json=payload)
    authorized = client.post(
        "/pipeline/run",
        headers=AUTH_HEADERS,
        json=payload,
    )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    assert authorized.json()["run_id"]
    assert authorized.json()["state"] == TaskState.AGUARDANDO_APROVACAO_HUMANA.value
    assert "endpoint_dry_run = True" in authorized.json()["diffs"][0]
    assert not target_path.exists()
    assert completion.call_count == 2
