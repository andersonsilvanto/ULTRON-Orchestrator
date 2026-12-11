import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.models_config import AliasConfig, ModelsConfig, ProviderConfig
from app.pipeline.contracts import (
    ApprovalDecision,
    CodeProposal,
    DocumentationProposal,
    FileChangeProposal,
    ProjectSpec,
    QAReport,
    TaskSpec,
    TaskState,
)
from app.pipeline.gate4_docs import (
    DocumentationEvidenceError,
    Gate4BlockedError,
    execute_gate4,
    validate_evidence_sources,
)
from app.pipeline.supervisor import PipelineSupervisor
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings

AUTH_HEADERS = {"Authorization": "Bearer gate4-test-key"}


def _task() -> TaskSpec:
    return TaskSpec(
        task_id="gate4-run",
        objective="Document the reviewed implementation",
        allowed_files=["src/feature.py"],
        acceptance_criteria=["The proposal has reviewable documentation"],
        data_class="public",
    )


def _project_spec() -> ProjectSpec:
    return ProjectSpec(
        technical_objective="Add a deterministic feature",
        files_involved=["src/feature.py"],
        input_contracts=["FeatureInput"],
        output_contracts=["FeatureResult"],
        acceptance_criteria=["The focused check passes"],
        risks=["The proposal is not applied automatically"],
    )


def _code_proposal() -> CodeProposal:
    return CodeProposal(
        summary="Provide a deterministic calculation",
        changes=[
            FileChangeProposal(
                file_path="src/feature.py",
                action="create",
                content="def calculate() -> int:\n    return 7\n",
                rationale="Add the reviewed feature",
            )
        ],
        test_notes=["Run the focused unit test"],
    )


def _qa_report(*, passed: bool = True) -> QAReport:
    return QAReport(
        passed=passed,
        execution_mode="static_only",
        checks_executed=["python_ast", "security_pattern_scan", "ruff"],
        summary="Static checks completed.",
    )


def _config() -> ModelsConfig:
    return ModelsConfig(
        aliases={
            "raciocinio": AliasConfig(
                min_tier="T1",
                candidates=["architect"],
            ),
            "rapido": AliasConfig(
                min_tier="T2",
                candidates=["coder"],
            ),
        },
        providers={
            "architect": ProviderConfig(
                provider="openai",
                model="architect-model",
                base_url="https://architect.invalid",
                tier="T1",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
            "coder": ProviderConfig(
                provider="openai",
                model="coder-model",
                base_url="https://coder.invalid",
                tier="T2",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
    )


def _response(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def _spec_response() -> dict[str, Any]:
    return _response(
        json.dumps(
            {
                "technical_objective": "Add a deterministic feature",
                "files_involved": ["src/feature.py"],
                "input_contracts": ["FeatureInput"],
                "output_contracts": ["FeatureResult"],
                "acceptance_criteria": ["The focused check passes"],
                "risks": [],
                "open_questions": [],
                "functions": [],
            }
        )
    )


def _coder_response() -> dict[str, Any]:
    return _response(
        json.dumps(
            {
                "summary": "Provide a deterministic calculation",
                "changes": [
                    {
                        "file_path": "src/feature.py",
                        "action": "create",
                        "content": "def calculate() -> int:\n    return 7\n",
                        "rationale": "Add the reviewed feature",
                    }
                ],
                "test_notes": ["Run the focused unit test"],
            }
        )
    )


def _ready_for_approval(supervisor: PipelineSupervisor, task_id: str) -> str:
    run = supervisor.create_run(task_id)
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
        agent="supervisora",
        model=None,
        reason="automated_gates_started",
        evidence=["task_scope_available"],
    )
    run = supervisor.transition(
        run.run_id,
        TaskState.EM_VALIDACAO,
        agent="supervisora",
        model=None,
        reason="automated_gates_passed",
        evidence=["qa_report_available"],
    )
    supervisor.transition(
        run.run_id,
        TaskState.AGUARDANDO_APROVACAO_HUMANA,
        agent="supervisora",
        model=None,
        reason="gate4_documents_ready_for_human_review",
        evidence=[
            "documentation_proposal_available",
            "human_approval_required",
        ],
    )
    return run.run_id


def test_pipeline_runs_gates_1_through_4_and_returns_verified_dry_run_docs(
    tmp_path: Path,
) -> None:
    supervisor = PipelineSupervisor(tmp_path / "runs")
    response = supervisor.run_initial_pipeline(
        _task(),
        _config(),
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: min(low, high),
        ),
        ProviderQuotaManager(),
        workspace_root=tmp_path,
        gate1_completion_adapter=Mock(return_value=_spec_response()),
        gate2_completion_adapter=Mock(return_value=_coder_response()),
    )

    assert response.state is TaskState.AGUARDANDO_APROVACAO_HUMANA
    assert response.qa_report is not None and response.qa_report.passed is True
    assert response.documentation_status == "pending_human_approval"
    assert [item.doc_type for item in response.documentation_proposals] == [
        "technical_4a",
        "final_4b",
    ]
    assert len(response.documentation_diffs) == 2
    for proposal in response.documentation_proposals:
        assert proposal.requires_human_approval is True
        assert "QAReport.passed" in proposal.evidence_sources
        assert "ProjectSpec.technical_objective" in proposal.evidence_sources
        assert "src/feature.py" in proposal.evidence_sources
        assert "return 7" not in proposal.content_markdown
        assert "--- /dev/null" in response.documentation_diffs[
            response.documentation_proposals.index(proposal)
        ]
    assert not (tmp_path / "src" / "feature.py").exists()
    assert not (tmp_path / "docs" / "technical" / "gate4-run-technical.md").exists()
    assert not (tmp_path / "docs" / "final" / "gate4-run-final.md").exists()

    state_file = tmp_path / "runs" / f"{response.run_id}.json"
    persisted = state_file.read_text(encoding="utf-8")
    assert "documentation_proposal_sha256:" in persisted
    assert "documentation_evidence_sources_verified" in persisted
    assert "return 7" not in persisted
    assert "Technical implementation record" not in persisted


def test_gate4_blocks_failed_qa_and_unverifiable_evidence(
    tmp_path: Path,
) -> None:
    with pytest.raises(Gate4BlockedError, match="gate3_qa_failed"):
        execute_gate4(
            _task(),
            _project_spec(),
            _code_proposal(),
            _qa_report(passed=False),
            workspace_root=tmp_path,
        )

    valid_result = execute_gate4(
        _task(),
        _project_spec(),
        _code_proposal(),
        _qa_report(),
        workspace_root=tmp_path,
    )
    empty_sources = valid_result.proposal.model_copy(
        update={"evidence_sources": []}
    )
    invalid_sources = valid_result.proposal.model_copy(
        update={
            "evidence_sources": [
                "ProjectSpec.technical_objective",
                "QAReport.passed",
                "../outside-secret.env",
            ]
        }
    )
    with pytest.raises(DocumentationEvidenceError, match="documentation_sources_missing"):
        validate_evidence_sources(
            empty_sources,
            _task(),
            _project_spec(),
            _code_proposal(),
            _qa_report(),
            workspace_root=tmp_path,
        )
    with pytest.raises(
        DocumentationEvidenceError,
        match="documentation_source_unverifiable",
    ):
        validate_evidence_sources(
            invalid_sources,
            _task(),
            _project_spec(),
            _code_proposal(),
            _qa_report(),
            workspace_root=tmp_path,
        )


def test_gate4_returns_diff_for_existing_document_without_writing(
    tmp_path: Path,
) -> None:
    target = tmp_path / "docs" / "technical" / "existing.md"
    target.parent.mkdir(parents=True)
    target.write_text("# Previous record\n", encoding="utf-8")

    result = execute_gate4(
        _task(),
        _project_spec(),
        _code_proposal(),
        _qa_report(),
        target_file="docs/technical/existing.md",
        workspace_root=tmp_path,
    )

    assert result.proposal.target_file == "docs/technical/existing.md"
    assert "--- a/docs/technical/existing.md" in result.diff
    assert "+++ b/docs/technical/existing.md" in result.diff
    assert target.read_text(encoding="utf-8") == "# Previous record\n"


@pytest.fixture
def approval_api(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[tuple[TestClient, PipelineSupervisor]]:
    monkeypatch.setenv("GATEWAY_API_KEY", "gate4-test-key")
    original_overrides = main.app.dependency_overrides.copy()
    supervisor = PipelineSupervisor(tmp_path / "approval-runs")
    main.app.dependency_overrides.clear()
    main.app.dependency_overrides[main.get_pipeline_supervisor] = lambda: supervisor
    yield TestClient(main.app), supervisor
    main.app.dependency_overrides.clear()
    main.app.dependency_overrides.update(original_overrides)


def test_human_approval_and_rejection_endpoint_is_protected_and_stateful(
    approval_api: tuple[TestClient, PipelineSupervisor],
    tmp_path: Path,
) -> None:
    client, supervisor = approval_api
    approved_run_id = _ready_for_approval(supervisor, "human-approved")
    rejected_run_id = _ready_for_approval(supervisor, "human-rejected")

    unauthorized = client.post(
        f"/pipeline/runs/{approved_run_id}/approve",
        json={"approved": True, "reviewer": "Anderson"},
    )
    assert unauthorized.status_code == 401
    assert supervisor.load_run(approved_run_id).state is (
        TaskState.AGUARDANDO_APROVACAO_HUMANA
    )

    approval = client.post(
        f"/pipeline/runs/{approved_run_id}/approve",
        headers=AUTH_HEADERS,
        json={
            "approved": True,
            "reviewer": "Anderson Silvanto",
            "notes": "Reviewed against the QA evidence.",
        },
    )
    assert approval.status_code == 200, approval.text
    assert approval.json()["state"] == TaskState.APROVADA.value
    assert approval.json()["documentation_status"] == "approved"

    duplicate = client.post(
        f"/pipeline/runs/{approved_run_id}/approve",
        headers=AUTH_HEADERS,
        json={"approved": True, "reviewer": "Anderson"},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "approval_state_conflict"

    non_gate4_run = supervisor.create_run("open-question-run")
    supervisor.transition(
        non_gate4_run.run_id,
        TaskState.PLANEJADA,
        agent="supervisora",
        model=None,
        reason="task_planned",
        evidence=["task_scope_available"],
    )
    supervisor.transition(
        non_gate4_run.run_id,
        TaskState.AGUARDANDO_APROVACAO_HUMANA,
        agent="supervisora",
        model=None,
        reason="project_spec_has_open_questions",
        evidence=["open_questions_require_human_decision"],
    )
    wrong_approval_stage = client.post(
        f"/pipeline/runs/{non_gate4_run.run_id}/approve",
        headers=AUTH_HEADERS,
        json={"approved": True, "reviewer": "Anderson"},
    )
    assert wrong_approval_stage.status_code == 409

    rejection = client.post(
        f"/pipeline/runs/{rejected_run_id}/approve",
        headers=AUTH_HEADERS,
        json={
            "approved": False,
            "reviewer": "Reviewer Two",
            "notes": "Needs another revision.",
        },
    )
    assert rejection.status_code == 200
    assert rejection.json()["state"] == TaskState.REPROVADA.value
    assert rejection.json()["documentation_status"] == "rejected"

    approval_state = (
        tmp_path
        / "approval-runs"
        / f"{approved_run_id}.json"
    ).read_text(encoding="utf-8")
    assert "Anderson Silvanto" not in approval_state
    assert "Reviewed against the QA evidence." not in approval_state
    assert "reviewer_sha256:" in approval_state


def test_approval_decision_contract_strips_reviewer_and_defaults_notes() -> None:
    decision = ApprovalDecision(approved=True, reviewer="  reviewer  ")
    assert decision.reviewer == "reviewer"
    assert decision.notes == ""


def test_documentation_proposal_collections_do_not_share_defaults() -> None:
    first = DocumentationProposal(
        doc_type="technical_4a",
        target_file="docs/technical/run.md",
        content_markdown="# Technical\n",
    )
    second = DocumentationProposal(
        doc_type="final_4b",
        target_file="docs/final/run.md",
        content_markdown="# Final\n",
    )
    first.evidence_sources.append("ProjectSpec.technical_objective")
    first.limitations.append("Human approval is pending.")
    assert second.evidence_sources == []
    assert second.limitations == []
