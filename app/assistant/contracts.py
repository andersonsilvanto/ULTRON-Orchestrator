from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models_config import DataClass
from app.pipeline.contracts import PipelineRunResponse

SessionId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]


class SessionMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(max_length=100_000)
    data_class: DataClass
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    provider_used: str | None = Field(default=None, max_length=128)
    tool_call_id: str | None = Field(default=None, max_length=256)


class MemoryFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    category: Literal["preference", "project", "routine", "technical"]
    key: str = Field(min_length=1, max_length=256)
    value: str = Field(min_length=1, max_length=4000)
    data_class: DataClass
    approved: bool = True


class PendingAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    tool_name: Literal["save_memory_fact", "create_pipeline_task"]
    description: str = Field(min_length=1, max_length=512)
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal[
        "AGUARDANDO_APROVACAO_HUMANA",
        "EXECUTADA",
        "REJEITADA",
    ] = "AGUARDANDO_APROVACAO_HUMANA"


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    message: str = Field(min_length=1, max_length=50_000)
    alias: str = Field(default="rapido", min_length=1, max_length=128)
    data_class: DataClass = "internal"


class AssistantToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    status: Literal["EXECUTADA", "AGUARDANDO_APROVACAO_HUMANA", "ERRO"]
    result: Any


class AssistantChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    message: str
    alias: str
    data_class: DataClass
    history: list[SessionMessage] = Field(default_factory=list)
    memory_facts: list[MemoryFact] = Field(default_factory=list)
    tools_executed: list[AssistantToolResult] = Field(default_factory=list)
    pending_actions: list[PendingAction] = Field(default_factory=list)
    provider_used: str | None = None
    model_used: str | None = None


class AssistantActionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool


class AssistantActionConfirmationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: PendingAction
    saved_fact: MemoryFact | None = None
    pipeline_run: PipelineRunResponse | None = None


class AssistantSessionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    messages: list[SessionMessage] = Field(default_factory=list)


class AssistantExecutionStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    status: Literal["IDLE", "PROCESSING", "EXECUTING_TOOL", "SEARCHING_MEMORY"]
    tool_name: str | None = None
