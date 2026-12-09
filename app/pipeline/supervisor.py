import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from app.models_config import ModelsConfig
from app.paths import user_data_path
from app.pipeline.contracts import (
    ApprovalDecision,
    DocumentationProposal,
    PipelineApprovalResponse,
    PipelineRunResponse,
    RunState,
    SandboxConfig,
    TaskSpec,
    TaskState,
    TransitionEvent,
)
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry

_ALLOWED_TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.PENDENTE: {TaskState.PLANEJADA},
    TaskState.PLANEJADA: {
        TaskState.EM_EXECUCAO,
        TaskState.BLOQUEADA_POR_COTA,
        TaskState.FALHA_REQUER_CORRECAO,
        TaskState.AGUARDANDO_APROVACAO_HUMANA,
        TaskState.REPROVADA,
    },
    TaskState.EM_EXECUCAO: {
        TaskState.EM_VALIDACAO,
        TaskState.BLOQUEADA_POR_COTA,
        TaskState.FALHA_REQUER_CORRECAO,
        TaskState.AGUARDANDO_APROVACAO_HUMANA,
        TaskState.REPROVADA,
    },
    TaskState.EM_VALIDACAO: {
        TaskState.EM_EXECUCAO,
        TaskState.APROVADA,
        TaskState.FALHA_REQUER_CORRECAO,
        TaskState.AGUARDANDO_APROVACAO_HUMANA,
        TaskState.REPROVADA,
    },
    TaskState.BLOQUEADA_POR_COTA: {
        TaskState.PLANEJADA,
        TaskState.REPROVADA,
    },
    TaskState.FALHA_REQUER_CORRECAO: {
        TaskState.PLANEJADA,
        TaskState.REPROVADA,
    },
    TaskState.AGUARDANDO_APROVACAO_HUMANA: {
        TaskState.PLANEJADA,
        TaskState.APROVADA,
        TaskState.REPROVADA,
    },
    TaskState.APROVADA: set(),
    TaskState.REPROVADA: set(),
}
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:/-]{1,256}$")


class PipelineStateError(RuntimeError):
    pass


class PipelineRunNotFoundError(PipelineStateError):
    pass


class PipelineApprovalConflictError(PipelineStateError):
    pass


class PipelineSupervisor:
    def __init__(self, state_dir: Path | None = None) -> None:
        configured_dir = state_dir or user_data_path(".context", "runs")
        self.state_dir = configured_dir.resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def create_run(
        self,
        task_id: str,
        *,
        run_id: str | None = None,
        checkpoint: str | None = None,
    ) -> RunState:
        state = RunState(
            run_id=run_id or uuid4().hex,
            task_id=task_id,
            checkpoint=checkpoint,
        )
        if self._path_for(state.run_id).exists():
            raise PipelineStateError("A pipeline run with this identifier exists.")
        self._persist(state)
        return state

    def load_run(self, run_id: str) -> RunState:
        path = self._path_for(run_id)
        try:
            serialized_state = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise PipelineRunNotFoundError(
                "The pipeline run does not exist."
            ) from exc
        try:
            return RunState.model_validate_json(serialized_state)
        except ValidationError as exc:
            raise PipelineStateError("The persisted pipeline state is invalid.") from exc

    def list_dashboard_runs(self, limit: int = 20) -> list[dict[str, str]]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100.")

        dashboard_states = {
            TaskState.AGUARDANDO_APROVACAO_HUMANA,
            TaskState.APROVADA,
            TaskState.REPROVADA,
            TaskState.BLOQUEADA_POR_COTA,
            TaskState.FALHA_REQUER_CORRECAO,
        }
        runs: list[dict[str, str]] = []
        for state_file in self.state_dir.glob("*.json"):
            state = self.load_run(state_file.stem)
            if state.state not in dashboard_states or not state.history:
                continue
            runs.append(
                {
                    "run_id": state.run_id,
                    "task_id": state.task_id,
                    "state": state.state.value,
                    "updated_at": state.history[-1].timestamp.isoformat(),
                }
            )
        runs.sort(key=lambda run: run["updated_at"], reverse=True)
        return runs[:limit]

    def transition(
        self,
        run_id: str,
        to_state: TaskState,
        *,
        agent: str,
        model: str | None,
        reason: str,
        evidence: list[str],
    ) -> RunState:
        state = self.load_run(run_id)
        if to_state not in _ALLOWED_TRANSITIONS[state.state]:
            raise PipelineStateError(
                f"Transition from {state.state.value} to {to_state.value} is not allowed."
            )
        if not evidence or any(not item.strip() for item in evidence):
            raise PipelineStateError("A state transition requires evidence.")
        if not _SAFE_IDENTIFIER.fullmatch(reason):
            raise PipelineStateError("Transition reasons must be safe identifiers.")
        if not _SAFE_IDENTIFIER.fullmatch(agent):
            raise PipelineStateError("Agent names must be safe identifiers.")
        if model is not None and not _SAFE_IDENTIFIER.fullmatch(model):
            raise PipelineStateError("Model names must be safe identifiers.")
        if any(not _SAFE_IDENTIFIER.fullmatch(item) for item in evidence):
            raise PipelineStateError("Evidence must contain safe identifiers only.")

        event = TransitionEvent(
            from_state=state.state,
            to_state=to_state,
            agent=agent,
            model=model,
            reason=reason,
            evidence=evidence,
        )
        updated_state = state.model_copy(
            update={
                "state": to_state,
                "history": [*state.history, event],
            }
        )
        self._persist(updated_state)
        return updated_state

    def consume_attempt(self, run_id: str, *, max_attempts: int) -> RunState:
        state = self.load_run(run_id)
        if state.attempts_consumed >= max_attempts:
            raise PipelineStateError("The task attempt limit has been reached.")
        updated_state = state.model_copy(
            update={"attempts_consumed": state.attempts_consumed + 1}
        )
        self._persist(updated_state)
        return updated_state

    def record_approval(
        self,
        run_id: str,
        decision: ApprovalDecision,
    ) -> PipelineApprovalResponse:
        state = self.load_run(run_id)
        if (
            state.state is not TaskState.AGUARDANDO_APROVACAO_HUMANA
            or not state.history
            or state.history[-1].reason != "gate4_documents_ready_for_human_review"
        ):
            raise PipelineApprovalConflictError(
                "The pipeline run is not waiting for Gate 4 human approval."
            )

        approved_state = TaskState.APROVADA if decision.approved else TaskState.REPROVADA
        decision_hash = hashlib.sha256(
            decision.model_dump_json().encode("utf-8")
        ).hexdigest()
        reviewer_hash = hashlib.sha256(
            decision.reviewer.encode("utf-8")
        ).hexdigest()
        evidence = [
            f"approval_decision_{'approved' if decision.approved else 'rejected'}",
            f"approval_sha256:{decision_hash}",
            f"reviewer_sha256:{reviewer_hash}",
        ]
        if decision.notes:
            notes_hash = hashlib.sha256(decision.notes.encode("utf-8")).hexdigest()
            evidence.append(f"approval_notes_sha256:{notes_hash}")

        try:
            final_state = self.transition(
                run_id,
                approved_state,
                agent="human_reviewer",
                model=None,
                reason="human_approved" if decision.approved else "human_rejected",
                evidence=evidence,
            )
        except PipelineStateError as exc:
            current_state = self.load_run(run_id)
            if (
                current_state.state is not TaskState.AGUARDANDO_APROVACAO_HUMANA
                or not current_state.history
                or current_state.history[-1].reason
                != "gate4_documents_ready_for_human_review"
            ):
                raise PipelineApprovalConflictError(
                    "The pipeline run is no longer waiting for Gate 4 human approval."
                ) from exc
            raise

        return PipelineApprovalResponse(
            run_id=final_state.run_id,
            state=final_state.state,
            documentation_status="approved" if decision.approved else "rejected",
        )

    def run_initial_pipeline(
        self,
        task_spec: TaskSpec,
        config: ModelsConfig,
        health: ProviderHealthRegistry,
        quota_manager: ProviderQuotaManager,
        *,
        gate1_alias: str = "raciocinio",
        gate2_alias: str = "rapido",
        sandbox_config: SandboxConfig | None = None,
        workspace_root: Path | None = None,
        gate1_completion_adapter: Callable[..., Any] | None = None,
        gate2_completion_adapter: Callable[..., Any] | None = None,
    ) -> PipelineRunResponse:
        from app.pipeline.gate1_spec import execute_gate1
        from app.pipeline.gate2_coder import execute_gate2
        from app.pipeline.gate3_qa import execute_gate3

        gate1_result = execute_gate1(
            task_spec,
            config,
            health,
            quota_manager,
            self,
            alias=gate1_alias,
            completion_adapter=gate1_completion_adapter,
            approve_on_success=False,
        )
        diagnostics = [item.code for item in gate1_result.diagnostics]
        if (
            gate1_result.project_spec is None
            or gate1_result.run_state.state is not TaskState.EM_VALIDACAO
        ):
            return PipelineRunResponse(
                run_id=gate1_result.run_state.run_id,
                state=gate1_result.run_state.state,
                project_spec=gate1_result.project_spec,
                diagnostics=diagnostics,
            )

        gate2_result = execute_gate2(
            task_spec,
            gate1_result.project_spec,
            config,
            health,
            quota_manager,
            self,
            gate1_result.run_state.run_id,
            alias=gate2_alias,
            workspace_root=workspace_root,
            completion_adapter=gate2_completion_adapter,
            await_human_review=False,
        )
        diagnostics.extend(gate2_result.diagnostics)
        if (
            gate2_result.code_proposal is None
            or gate2_result.run_state.state is not TaskState.EM_VALIDACAO
        ):
            return PipelineRunResponse(
                run_id=gate2_result.run_state.run_id,
                state=gate2_result.run_state.state,
                project_spec=gate1_result.project_spec,
                diffs=list(gate2_result.diffs),
                diagnostics=diagnostics,
            )

        self.transition(
            gate2_result.run_state.run_id,
            TaskState.EM_EXECUCAO,
            agent="qa",
            model=None,
            reason="gate3_started",
            evidence=["gate2_proposal_scope_validated"],
        )
        qa_report = execute_gate3(
            task_spec,
            gate1_result.project_spec,
            gate2_result.code_proposal,
            sandbox_config or SandboxConfig(),
            workspace_root=workspace_root,
        )
        report_hash = hashlib.sha256(
            qa_report.model_dump_json().encode("utf-8")
        ).hexdigest()
        report_evidence = [f"qa_report_sha256:{report_hash}"]
        documentation_proposals: list[DocumentationProposal] = []
        documentation_diffs: list[str] = []
        if qa_report.passed:
            self.transition(
                gate2_result.run_state.run_id,
                TaskState.EM_VALIDACAO,
                agent="supervisora",
                model=None,
                reason="gate3_qa_passed",
                evidence=[*report_evidence, "static_or_isolated_checks_passed"],
            )
            from app.pipeline.gate4_docs import (
                DocumentationType,
                Gate4Error,
                Gate4Result,
                execute_gate4,
            )

            documentation_results: list[Gate4Result] = []
            doc_types: tuple[DocumentationType, ...] = ("technical_4a", "final_4b")
            try:
                for doc_type in doc_types:
                    documentation_results.append(
                        execute_gate4(
                            task_spec,
                            gate1_result.project_spec,
                            gate2_result.code_proposal,
                            qa_report,
                            doc_type=doc_type,
                            workspace_root=workspace_root,
                        )
                    )
            except Gate4Error as exc:
                diagnostics.append(exc.code)
                final_state = self.transition(
                    gate2_result.run_state.run_id,
                    TaskState.FALHA_REQUER_CORRECAO,
                    agent="supervisora",
                    model=None,
                    reason="gate4_documentation_blocked",
                    evidence=[*report_evidence, "documentation_generation_failed"],
                )
                return PipelineRunResponse(
                    run_id=final_state.run_id,
                    state=final_state.state,
                    project_spec=gate1_result.project_spec,
                    diffs=list(gate2_result.diffs),
                    diagnostics=diagnostics,
                    qa_report=qa_report,
                )

            documentation_proposals = [
                result.proposal for result in documentation_results
            ]
            documentation_diffs = [
                result.diff for result in documentation_results
            ]
            documentation_hash = hashlib.sha256(
                json.dumps(
                    [
                        proposal.model_dump(mode="json")
                        for proposal in documentation_proposals
                    ],
                    ensure_ascii=True,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            documentation_diff_hash = hashlib.sha256(
                "\n".join(documentation_diffs).encode("utf-8")
            ).hexdigest()
            final_state = self.transition(
                gate2_result.run_state.run_id,
                TaskState.AGUARDANDO_APROVACAO_HUMANA,
                agent="supervisora",
                model=None,
                reason="gate4_documents_ready_for_human_review",
                evidence=[
                    *report_evidence,
                    f"documentation_proposal_sha256:{documentation_hash}",
                    f"documentation_diffs_sha256:{documentation_diff_hash}",
                    "gate4_technical_4a_ready",
                    "gate4_final_4b_ready",
                    "documentation_evidence_sources_verified",
                    "human_approval_required",
                ],
            )
        else:
            attempts_exhausted = (
                gate2_result.run_state.attempts_consumed >= task_spec.max_attempts
            )
            final_state = self.transition(
                gate2_result.run_state.run_id,
                (
                    TaskState.REPROVADA
                    if attempts_exhausted
                    else TaskState.FALHA_REQUER_CORRECAO
                ),
                agent="supervisora",
                model=None,
                reason=(
                    "gate3_attempts_exhausted"
                    if attempts_exhausted
                    else "gate3_qa_failed"
                ),
                evidence=[*report_evidence, "gate3_qa_failed"],
            )
            diagnostics.append("gate3_qa_failed")

        return PipelineRunResponse(
            run_id=final_state.run_id,
            state=final_state.state,
            project_spec=gate1_result.project_spec,
            diffs=list(gate2_result.diffs),
            diagnostics=diagnostics,
            qa_report=qa_report,
            documentation_proposals=documentation_proposals,
            documentation_diffs=documentation_diffs,
            documentation_status=(
                "pending_human_approval" if qa_report.passed else "not_started"
            ),
        )

    def _path_for(self, run_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
            raise PipelineStateError("The pipeline run identifier is invalid.")
        path = (self.state_dir / f"{run_id}.json").resolve()
        if path.parent != self.state_dir:
            raise PipelineStateError("The pipeline run path is invalid.")
        return path

    def _persist(self, state: RunState) -> None:
        path = self._path_for(state.run_id)
        temporary_path = path.with_suffix(".json.tmp")
        try:
            temporary_path.write_text(
                json.dumps(
                    state.model_dump(mode="json"),
                    ensure_ascii=True,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary_path.replace(path)
        except OSError as exc:
            raise PipelineStateError("The pipeline state could not be persisted.") from exc
