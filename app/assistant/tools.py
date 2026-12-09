import copy
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.assistant.contracts import MemoryFact, PendingAction
from app.assistant.memory import ApprovedFactsStore, sanitize_memory_fact
from app.models_config import DataClass, ModelsConfig, provider_credentials_available
from app.pipeline.contracts import TaskSpec
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry

_DATA_CLASS_RANK: dict[DataClass, int] = {
    "public": 0,
    "internal": 1,
    "private": 2,
}


class AssistantToolError(RuntimeError):
    pass


class _EmptyArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _SaveMemoryFactArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["preference", "project", "routine", "technical"]
    key: str = Field(min_length=1, max_length=256)
    value: str = Field(min_length=1, max_length=4000)
    data_class: DataClass = "internal"


class _CreatePipelineTaskArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=4000)
    allowed_files: list[str] = Field(min_length=1, max_length=50)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=50)
    data_class: DataClass = "internal"
    min_tier: Literal["T1", "T2", "T3"] = "T2"


class AssistantTools:
    def __init__(
        self,
        config: ModelsConfig,
        health: ProviderHealthRegistry,
        quota_manager: ProviderQuotaManager,
        facts_store: ApprovedFactsStore,
        *,
        project_root: Path,
    ) -> None:
        self.config = config
        self.health = health
        self.quota_manager = quota_manager
        self.facts_store = facts_store
        self.project_root = project_root.resolve()

    @staticmethod
    def definitions() -> list[dict[str, Any]]:
        return copy.deepcopy(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_system_datetime",
                        "description": "Get the current local date, time and weekday.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_providers_status",
                        "description": (
                            "Get provider health and remaining RPM/RPD quotas "
                            "without credentials."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_project_context",
                        "description": (
                            "Read allowlisted project context and approved "
                            "long-term memory facts."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "save_memory_fact",
                        "description": (
                            "Propose saving a sanitized memory fact; this only "
                            "creates a pending action and never writes immediately."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "category": {
                                    "type": "string",
                                    "enum": [
                                        "preference",
                                        "project",
                                        "routine",
                                        "technical",
                                    ],
                                },
                                "key": {"type": "string"},
                                "value": {"type": "string"},
                                "data_class": {
                                    "type": "string",
                                    "enum": ["public", "internal", "private"],
                                },
                            },
                            "required": ["category", "key", "value"],
                            "additionalProperties": False,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "create_pipeline_task",
                        "description": (
                            "Prepare a Pipeline task for explicit human approval; "
                            "does not start the Pipeline."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "objective": {"type": "string"},
                                "allowed_files": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "acceptance_criteria": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "data_class": {
                                    "type": "string",
                                    "enum": ["public", "internal", "private"],
                                },
                                "min_tier": {
                                    "type": "string",
                                    "enum": ["T1", "T2", "T3"],
                                },
                            },
                            "required": ["objective", "allowed_files"],
                            "additionalProperties": False,
                        },
                    },
                },
            ]
        )

    def execute_read(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        data_class: DataClass,
    ) -> dict[str, Any]:
        _EmptyArguments.model_validate(arguments)
        if tool_name == "get_system_datetime":
            now = datetime.now().astimezone()
            return {
                "date": now.date().isoformat(),
                "time": now.timetz().isoformat(),
                "weekday": now.strftime("%A"),
                "timezone": now.tzname(),
            }
        if tool_name == "get_providers_status":
            return {"providers": self._provider_status()}
        if tool_name == "get_project_context":
            return self._project_context(data_class)
        raise AssistantToolError("The requested read tool is not available.")

    def prepare_action(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> PendingAction:
        action_id = uuid4().hex
        if tool_name == "save_memory_fact":
            parsed = _SaveMemoryFactArguments.model_validate(arguments)
            fact = sanitize_memory_fact(
                MemoryFact(
                    fact_id=uuid4().hex,
                    category=parsed.category,
                    key=parsed.key,
                    value=parsed.value,
                    data_class=parsed.data_class,
                    approved=False,
                )
            )
            return PendingAction(
                action_id=action_id,
                tool_name="save_memory_fact",
                description=f"Save approved memory fact: {fact.key}",
                arguments={"fact": fact.model_dump(mode="json")},
            )
        if tool_name == "create_pipeline_task":
            parsed = _CreatePipelineTaskArguments.model_validate(arguments)
            task = TaskSpec(
                task_id=f"assistant-{uuid4().hex}",
                objective=parsed.objective,
                allowed_files=parsed.allowed_files,
                acceptance_criteria=parsed.acceptance_criteria,
                data_class=parsed.data_class,
                min_tier=parsed.min_tier,
            )
            return PendingAction(
                action_id=action_id,
                tool_name="create_pipeline_task",
                description="Start a reviewed task in the four-gate Pipeline.",
                arguments={"task_spec": task.model_dump(mode="json")},
            )
        raise AssistantToolError("The requested action tool is not available.")

    def _provider_status(self) -> list[dict[str, Any]]:
        providers: list[dict[str, Any]] = []
        for name, provider in self.config.providers.items():
            health = self.health.snapshot(name)
            quota = self.quota_manager.snapshot(name, provider)
            credentials_available = provider_credentials_available(provider)
            enabled = provider.enabled and credentials_available
            providers.append(
                {
                    "name": name,
                    "provider": provider.provider,
                    "model": provider.model,
                    "status": (
                        "disabled"
                        if not enabled
                        else health.status
                    ),
                    "cooldown_seconds_remaining": (
                        round(health.cooldown_seconds_remaining, 1)
                        if enabled
                        else 0.0
                    ),
                    "rpm_remaining": quota.minute_remaining,
                    "rpd_remaining": quota.day_remaining,
                }
            )
        return providers

    def _project_context(self, data_class: DataClass) -> dict[str, Any]:
        context_path = self.project_root / ".context" / "activeContext.md"
        resolved_path = context_path.resolve()
        try:
            resolved_path.relative_to(self.project_root)
        except ValueError as exc:
            raise AssistantToolError(
                "The allowlisted project context path is invalid."
            ) from exc
        if context_path.is_symlink():
            raise AssistantToolError(
                "The allowlisted project context must not be a symlink."
            )
        context = ""
        if data_class != "public":
            try:
                context = (
                    resolved_path.read_text(encoding="utf-8")[:8000]
                    if resolved_path.exists()
                    else ""
                )
            except OSError as exc:
                raise AssistantToolError(
                    "The allowlisted project context could not be read."
                ) from exc

        maximum_rank = _DATA_CLASS_RANK[data_class]
        facts = [
            fact.model_dump(mode="json")
            for fact in self.facts_store.list_facts()
            if _DATA_CLASS_RANK[fact.data_class] <= maximum_rank
        ]
        return {"project_context": context, "approved_facts": facts}
