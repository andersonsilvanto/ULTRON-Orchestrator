import difflib
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import litellm
from fastapi import HTTPException
from pydantic import ValidationError

from app.gateway import invoke_gateway_candidates, prepare_gateway_candidates
from app.models_config import ModelsConfig, provider_api_key
from app.pipeline.contracts import (
    CodeProposal,
    FileChangeProposal,
    ProjectSpec,
    RunState,
    TaskSpec,
    TaskState,
)
from app.pipeline.paths import (
    ProposalPathError,
    normalize_allowed_files,
    normalize_workspace_path,
)
from app.pipeline.supervisor import PipelineStateError, PipelineSupervisor
from app.quota import ProviderQuotaManager, QuotaExceededError
from app.resilience import (
    NoAvailableProviderError,
    ProviderHealthRegistry,
    sanitized_provider_error_code,
)
from app.routing import ProviderCandidate

_SYSTEM_PROMPT = (
    "Return exactly one JSON object with summary, changes, and test_notes. "
    "Each change must contain file_path, action (create or modify), complete "
    "file content, and rationale. Use only paths in allowed_files. Do not "
    "execute code, tools, tests, or commands. The result is a reviewable "
    "proposal only and will not be written to disk."
)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProposalValidationError(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Gate2Result:
    code_proposal: CodeProposal | None
    diffs: tuple[str, ...]
    run_state: RunState
    diagnostics: tuple[str, ...] = ()


def execute_gate2(
    task: TaskSpec,
    project_spec: ProjectSpec,
    config: ModelsConfig,
    health: ProviderHealthRegistry,
    quota_manager: ProviderQuotaManager,
    supervisor: PipelineSupervisor,
    run_id: str,
    *,
    alias: str = "rapido",
    workspace_root: Path | None = None,
    completion_adapter: Callable[..., Any] | None = None,
    await_human_review: bool = True,
) -> Gate2Result:
    adapter = (
        litellm.completion
        if completion_adapter is None
        else completion_adapter
    )
    root = (workspace_root or _PROJECT_ROOT).resolve()
    run_state = supervisor.load_run(run_id)
    if run_state.task_id != task.task_id or run_state.state is not TaskState.EM_VALIDACAO:
        raise PipelineStateError(
            "Gate 2 requires the validated Gate 1 state for the same task."
        )
    if project_spec.open_questions:
        run_state = supervisor.transition(
            run_id,
            TaskState.AGUARDANDO_APROVACAO_HUMANA,
            agent="supervisora",
            model=None,
            reason="project_spec_has_open_questions",
            evidence=["open_questions_require_human_decision"],
        )
        return Gate2Result(
            None,
            (),
            run_state,
            ("open_questions_require_human_decision",),
        )

    run_state = supervisor.transition(
        run_id,
        TaskState.EM_EXECUCAO,
        agent="programador",
        model=None,
        reason="gate2_started",
        evidence=["gate1_project_spec_validated"],
    )
    try:
        allowed_files = normalize_allowed_files(task.allowed_files, root)
    except ProposalPathError as exc:
        run_state = _transition_failure(
            supervisor,
            run_id,
            reason=exc.code,
            evidence=["allowlist_validation_failed"],
        )
        return Gate2Result(None, (), run_state, (exc.code,))

    remaining_attempts = task.max_attempts - run_state.attempts_consumed
    if remaining_attempts <= 0:
        run_state = _transition_failure(
            supervisor,
            run_id,
            reason="task_attempt_limit_reached",
            evidence=["no_attempts_remaining_for_gate2"],
        )
        return Gate2Result(
            None,
            (),
            run_state,
            ("task_attempt_limit_reached",),
        )

    diagnostics: list[str] = []
    for attempt in range(1, remaining_attempts + 1):
        try:
            candidates = prepare_gateway_candidates(
                config,
                alias,
                task.data_class,
                health,
                quota_manager,
                min_tier=task.min_tier,
            )
        except QuotaExceededError:
            run_state = supervisor.transition(
                run_id,
                TaskState.BLOQUEADA_POR_COTA,
                agent="supervisora",
                model=None,
                reason="eligible_provider_quota_exhausted",
                evidence=["quota_policy_checked"],
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))
        except NoAvailableProviderError:
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="eligible_provider_unavailable",
                evidence=["provider_health_checked"],
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))
        except HTTPException:
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="no_eligible_provider",
                evidence=["routing_policy_rejected_candidates"],
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))

        supervisor.consume_attempt(run_id, max_attempts=task.max_attempts)
        try:
            invocation = invoke_gateway_candidates(
                candidates,
                lambda candidate: adapter(
                    **_completion_options(
                        candidate,
                        task,
                        project_spec,
                        config.providers[candidate.name].max_tokens_per_request,
                        api_key=provider_api_key(config.providers[candidate.name]),
                    )
                ),
                config,
                health,
                quota_manager,
            )
        except QuotaExceededError:
            run_state = supervisor.transition(
                run_id,
                TaskState.BLOQUEADA_POR_COTA,
                agent="supervisora",
                model=None,
                reason="eligible_provider_quota_exhausted",
                evidence=["quota_policy_checked"],
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))
        except NoAvailableProviderError:
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="eligible_provider_unavailable",
                evidence=["provider_health_checked"],
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))

        model = invocation.candidate.target.model
        if invocation.error is not None or invocation.response is None:
            error_code = (
                sanitized_provider_error_code(invocation.error)
                if invocation.error is not None
                else "provider_error"
            )
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason=f"provider_{error_code}",
                evidence=["provider_invocation_failed"],
                model=model,
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))

        content = _response_content(invocation.response)
        try:
            if content is None:
                raise json.JSONDecodeError("Missing JSON content", "", 0)
            payload = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            diagnostics.append("invalid_json")
            if attempt < remaining_attempts:
                continue
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="gate2_json_attempts_exhausted",
                evidence=["invalid_json_after_max_attempts"],
                model=model,
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))

        try:
            proposal = CodeProposal.model_validate(payload)
        except ValidationError:
            diagnostics.append("invalid_code_proposal")
            if attempt < remaining_attempts:
                continue
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="gate2_schema_attempts_exhausted",
                evidence=["invalid_schema_after_max_attempts"],
                model=model,
            )
            return Gate2Result(None, (), run_state, tuple(diagnostics))

        try:
            changes = _validate_changes(proposal, allowed_files, root)
        except ProposalPathError as exc:
            run_state = supervisor.transition(
                run_id,
                TaskState.REPROVADA,
                agent="supervisora",
                model=model,
                reason=exc.code,
                evidence=["proposal_rejected_by_scope_policy"],
            )
            return Gate2Result(None, (), run_state, (exc.code,))
        except ProposalValidationError as exc:
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason=exc.code,
                evidence=["proposal_validation_failed"],
                model=model,
            )
            return Gate2Result(None, (), run_state, (exc.code,))

        try:
            diffs = _build_unified_diffs(changes)
        except (OSError, UnicodeError):
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="proposal_file_unreadable",
                evidence=["dry_run_diff_generation_failed"],
                model=model,
            )
            return Gate2Result(
                proposal,
                (),
                run_state,
                ("proposal_file_unreadable",),
            )
        if not any(diffs):
            run_state = _transition_failure(
                supervisor,
                run_id,
                reason="proposal_contains_no_changes",
                evidence=["empty_unified_diff"],
                model=model,
            )
            return Gate2Result(
                proposal,
                (),
                run_state,
                ("proposal_contains_no_changes",),
            )

        run_state = supervisor.transition(
            run_id,
            TaskState.EM_VALIDACAO,
            agent="supervisora",
            model=model,
            reason="gate2_scope_and_diff_validated",
            evidence=[
                "all_changes_within_allowed_files",
                f"unified_diff_sha256:{_diff_sha256(diffs)}",
            ],
        )
        if await_human_review:
            run_state = supervisor.transition(
                run_id,
                TaskState.AGUARDANDO_APROVACAO_HUMANA,
                agent="supervisora",
                model=model,
                reason="dry_run_requires_human_review",
                evidence=["no_files_written", "reviewable_diff_available"],
            )
        return Gate2Result(proposal, tuple(diffs), run_state, tuple(diagnostics))

    raise RuntimeError("Gate 2 ended without a terminal result.")


def _validate_changes(
    proposal: CodeProposal,
    allowed_files: set[str],
    workspace_root: Path,
) -> list[tuple[FileChangeProposal, str, Path]]:
    changes: list[tuple[FileChangeProposal, str, Path]] = []
    seen_paths: set[str] = set()
    for change in proposal.changes:
        relative, target = normalize_workspace_path(
            change.file_path,
            workspace_root,
        )
        normalized = relative.casefold()
        if normalized not in allowed_files:
            raise ProposalPathError("proposal_outside_allowed_files")
        if normalized in seen_paths:
            raise ProposalPathError("duplicate_file_change")
        seen_paths.add(normalized)
        if change.action == "create" and target.exists():
            raise ProposalValidationError("create_target_already_exists")
        if change.action == "modify" and not target.is_file():
            raise ProposalValidationError("modify_target_not_found")
        changes.append((change, relative, target))
    return changes


def _build_unified_diffs(
    changes: list[tuple[FileChangeProposal, str, Path]],
) -> list[str]:
    diffs: list[str] = []
    for change, relative_path, target in changes:
        original_lines = (
            target.read_text(encoding="utf-8").splitlines(keepends=True)
            if change.action == "modify"
            else []
        )
        proposed_lines = change.content.splitlines(keepends=True)
        from_file = f"a/{relative_path}" if change.action == "modify" else "/dev/null"
        to_file = f"b/{relative_path}"
        diffs.append(
            "".join(
                difflib.unified_diff(
                    original_lines,
                    proposed_lines,
                    fromfile=from_file,
                    tofile=to_file,
                )
            )
        )
    return diffs


def _diff_sha256(diffs: list[str]) -> str:
    return hashlib.sha256("\n".join(diffs).encode("utf-8")).hexdigest()


def _completion_options(
    candidate: ProviderCandidate,
    task: TaskSpec,
    project_spec: ProjectSpec,
    max_tokens: int,
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    model = (
        f"ollama/{candidate.target.model}"
        if candidate.target.provider == "ollama"
        else f"{candidate.target.provider}/{candidate.target.model}"
    )
    request_context = {
        "task": task.model_dump(mode="json"),
        "project_spec": project_spec.model_dump(mode="json"),
    }
    options: dict[str, Any] = {
        "model": model,
        "api_base": candidate.target.base_url,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(request_context, ensure_ascii=True),
            },
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if api_key is not None:
        options["api_key"] = api_key
    return options


def _response_content(response: Any) -> str | None:
    response_data = (
        response.model_dump(exclude_none=True)
        if hasattr(response, "model_dump")
        else response
    )
    if not isinstance(response_data, dict):
        return None
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    return content if isinstance(content, str) else None


def _transition_failure(
    supervisor: PipelineSupervisor,
    run_id: str,
    *,
    reason: str,
    evidence: list[str],
    model: str | None = None,
) -> RunState:
    return supervisor.transition(
        run_id,
        TaskState.FALHA_REQUER_CORRECAO,
        agent="supervisora",
        model=model,
        reason=reason,
        evidence=evidence,
    )
