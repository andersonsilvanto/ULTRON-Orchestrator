import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from app.models_config import (
    AliasConfig,
    DataClass,
    ModelsConfig,
    ProviderConfig,
    Tier,
)
from app.pipeline.contracts import (
    FunctionSpec,
    ProjectSpec,
    RunState,
    TaskSpec,
    TaskState,
    TransitionEvent,
)
from app.pipeline.gate1_spec import execute_gate1
from app.pipeline.supervisor import PipelineStateError, PipelineSupervisor
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings


def _config(
    *,
    provider: str = "openai",
    model: str = "architect-model",
    tier: Tier = "T1",
    data_classes: list[DataClass] | None = None,
) -> ModelsConfig:
    return ModelsConfig(
        aliases={
            "raciocinio": AliasConfig(
                min_tier="T1",
                candidates=["architect"],
            )
        },
        providers={
            "architect": ProviderConfig(
                provider=provider,
                model=model,
                base_url=(
                    "http://127.0.0.1:11434"
                    if provider == "ollama"
                    else "https://provider.invalid"
                ),
                tier=tier,
                data_classes=data_classes or ["public", "internal"],
                enabled=True,
                privacy_policy_approved=True,
            )
        },
    )


def _response(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def _project_spec(
    *,
    open_questions: list[str] | None = None,
    files_involved: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "technical_objective": "Add the requested capability",
            "files_involved": files_involved or ["app/example.py"],
            "input_contracts": ["TaskSpec"],
            "output_contracts": ["ProjectSpec"],
            "acceptance_criteria": ["A focused test passes"],
            "risks": [],
            "open_questions": open_questions or [],
            "functions": [],
        }
    )


def _execute(
    *,
    task: TaskSpec | None = None,
    config: ModelsConfig | None = None,
    supervisor: PipelineSupervisor,
    completion_adapter: Mock,
):
    return execute_gate1(
        task
        or TaskSpec(
            task_id="task-1",
            objective="Create a testable spec",
            allowed_files=["app/example.py"],
        ),
        config or _config(),
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: low,
        ),
        ProviderQuotaManager(),
        supervisor,
        completion_adapter=completion_adapter,
    )


def test_contracts_use_independent_collection_defaults() -> None:
    first_task = TaskSpec(task_id="one", objective="First")
    second_task = TaskSpec(task_id="two", objective="Second")
    first_task.allowed_files.append("app/one.py")
    assert second_task.allowed_files == []

    first_spec = ProjectSpec(
        technical_objective="First",
        acceptance_criteria=["test passes"],
    )
    second_spec = ProjectSpec(
        technical_objective="Second",
        acceptance_criteria=["test passes"],
    )
    first_spec.files_involved.append("app/one.py")
    assert second_spec.files_involved == []

    first_function = FunctionSpec(
        name="first",
        technical_objective="First",
        acceptance_criteria=["test passes"],
    )
    second_function = FunctionSpec(
        name="second",
        technical_objective="Second",
        acceptance_criteria=["test passes"],
    )
    first_function.files_involved.append("app/one.py")
    assert second_function.files_involved == []

    first_run = RunState(run_id="run-one", task_id="one")
    second_run = RunState(run_id="run-two", task_id="two")
    first_run.history.append(
        TransitionEvent(
            from_state=TaskState.PENDENTE,
            to_state=TaskState.PLANEJADA,
            agent="supervisora",
            reason="planned",
            evidence=["task_received"],
        )
    )
    assert second_run.history == []


def test_gate1_validates_spec_and_persists_approval_evidence(
    tmp_path: Path,
) -> None:
    supervisor = PipelineSupervisor(tmp_path)
    completion = Mock(return_value=_response(_project_spec()))

    result = _execute(supervisor=supervisor, completion_adapter=completion)

    assert result.project_spec is not None
    assert result.run_state.state is TaskState.APROVADA
    assert result.run_state.attempts_consumed == 1
    assert result.run_state.history[-1].evidence == [
        "project_spec_schema_validated"
    ]
    assert supervisor.load_run(result.run_state.run_id) == result.run_state
    completion.assert_called_once()
    assert completion.call_args.kwargs["model"] == "openai/architect-model"


def test_gate1_pauses_for_open_questions(tmp_path: Path) -> None:
    supervisor = PipelineSupervisor(tmp_path)
    completion = Mock(
        return_value=_response(_project_spec(open_questions=["Confirm API shape"]))
    )

    result = _execute(supervisor=supervisor, completion_adapter=completion)

    assert result.project_spec is not None
    assert result.run_state.state is TaskState.AGUARDANDO_APROVACAO_HUMANA
    assert result.run_state.history[-1].evidence == [
        "open_questions_require_human_decision"
    ]


def test_gate1_counts_invalid_json_retries_and_stops_at_max_attempts(
    tmp_path: Path,
) -> None:
    supervisor = PipelineSupervisor(tmp_path)
    completion = Mock(
        side_effect=[
            _response("not-json-secret"),
            _response('{"technical_objective": "missing acceptance criteria"}'),
        ]
    )
    task = TaskSpec(
        task_id="task-2",
        objective="Do not persist this objective",
        max_attempts=2,
    )

    result = _execute(
        task=task,
        supervisor=supervisor,
        completion_adapter=completion,
    )

    assert result.project_spec is None
    assert result.run_state.state is TaskState.FALHA_REQUER_CORRECAO
    assert result.run_state.attempts_consumed == 2
    assert [item.code for item in result.diagnostics] == [
        "invalid_json",
        "invalid_project_spec",
    ]
    persisted = (tmp_path / f"{result.run_state.run_id}.json").read_text(
        encoding="utf-8"
    )
    assert "not-json-secret" not in persisted
    assert "Do not persist this objective" not in persisted


def test_private_gate1_never_invokes_remote_provider(tmp_path: Path) -> None:
    supervisor = PipelineSupervisor(tmp_path)
    completion = Mock()
    task = TaskSpec(
        task_id="private-task",
        objective="Private objective",
        data_class="private",
    )

    result = _execute(
        task=task,
        config=_config(data_classes=["private"]),
        supervisor=supervisor,
        completion_adapter=completion,
    )

    assert result.run_state.state is TaskState.FALHA_REQUER_CORRECAO
    assert result.run_state.attempts_consumed == 0
    completion.assert_not_called()


def test_gate1_enforces_task_minimum_tier(tmp_path: Path) -> None:
    config = ModelsConfig(
        aliases={
            "raciocinio": AliasConfig(
                min_tier="T3",
                candidates=["tier2", "tier1"],
            )
        },
        providers={
            "tier2": ProviderConfig(
                provider="openai",
                model="tier2-model",
                base_url="https://tier2.invalid",
                tier="T2",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
            "tier1": ProviderConfig(
                provider="openai",
                model="tier1-model",
                base_url="https://tier1.invalid",
                tier="T1",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
    )
    completion = Mock(return_value=_response(_project_spec()))

    result = _execute(
        task=TaskSpec(
            task_id="tier-task",
            objective="Respect the configured minimum",
            allowed_files=["app/example.py"],
            data_class="public",
            min_tier="T1",
        ),
        config=config,
        supervisor=PipelineSupervisor(tmp_path),
        completion_adapter=completion,
    )

    assert result.run_state.state is TaskState.APROVADA
    assert completion.call_args.kwargs["model"] == "openai/tier1-model"


def test_gate1_retries_specification_outside_allowed_files(tmp_path: Path) -> None:
    completion = Mock(
        side_effect=[
            _response(_project_spec(files_involved=["app/outside.py"])),
            _response(_project_spec()),
        ]
    )

    result = _execute(
        supervisor=PipelineSupervisor(tmp_path),
        completion_adapter=completion,
    )

    assert result.project_spec is not None
    assert result.run_state.state is TaskState.APROVADA
    assert result.run_state.attempts_consumed == 2
    assert result.diagnostics[0].fields == ["files_involved"]


def test_supervisor_rejects_transitions_without_verifiable_evidence(
    tmp_path: Path,
) -> None:
    supervisor = PipelineSupervisor(tmp_path)
    run = supervisor.create_run("task-3", run_id="safe-run")

    with pytest.raises(PipelineStateError, match="is not allowed"):
        supervisor.transition(
            run.run_id,
            TaskState.APROVADA,
            agent="supervisora",
            model=None,
            reason="skip_required_gates",
            evidence=["some_evidence"],
        )

    with pytest.raises(PipelineStateError, match="requires evidence"):
        supervisor.transition(
            run.run_id,
            TaskState.PLANEJADA,
            agent="supervisora",
            model=None,
            reason="task_planned",
            evidence=[],
        )

    assert supervisor.load_run(run.run_id).state is TaskState.PENDENTE
