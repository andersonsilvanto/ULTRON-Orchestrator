import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter, time
from typing import Annotated, Any, Literal
from uuid import uuid4

import httpx
import litellm
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from openai import APIError as ProviderAPIError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from starlette.background import BackgroundTask

from app.assistant.contracts import (
    AssistantActionConfirmationResponse,
    AssistantActionDecision,
    AssistantChatRequest,
    AssistantChatResponse,
    AssistantExecutionStatus,
    AssistantSessionResponse,
    SessionId,
)
from app.assistant.memory import (
    ApprovedFactsStore,
    AssistantMemoryError,
    AssistantMemoryStore,
    PendingActionConflictError,
)
from app.assistant.service import AssistantService, AssistantServiceError
from app.assistant.voice import (
    MAX_AUDIO_UPLOAD_BYTES,
    VoiceEngineUnavailable,
    VoiceSpeakRequest,
    VoiceTranscribeResponse,
    audio_suffix_for_content_type,
    cleanup_audio_temp_file,
    configured_voice,
    create_audio_temp_file,
    synthesize_edge_tts,
    transcribe_local_audio,
)
from app.gateway import invoke_gateway_candidates, prepare_gateway_candidates
from app.models_config import (
    DataClass,
    ModelsConfig,
    ProviderConfig,
    get_telemetry_retention_days,
    load_models_config,
    provider_api_key,
    provider_credentials_available,
)
from app.paths import (
    data_path,
    resource_path,
    resource_root,
    user_data_path,
    user_data_root,
    workspace_root,
)
from app.pipeline.contracts import (
    ApprovalDecision,
    PipelineApprovalResponse,
    PipelineRunRequest,
    PipelineRunResponse,
)
from app.pipeline.supervisor import (
    PipelineApprovalConflictError,
    PipelineRunNotFoundError,
    PipelineStateError,
    PipelineSupervisor,
)
from app.quota import ProviderQuotaManager, QuotaExceededError
from app.resilience import (
    NoAvailableProviderError,
    ProviderHealthRegistry,
    ResilienceSettings,
    sanitized_provider_error_code,
)
from app.routing import ProviderCandidate, is_loopback_url
from app.secrets_manager import (
    SecretStoreUnavailable,
    get_keyring_secret,
    get_secret,
    keyring_is_available,
    remove_retired_credentials,
    secret_is_configured,
    set_secret,
)
from app.security import (
    AUTO_LOGIN_COOKIE,
    get_auto_login_token,
    is_same_origin_loopback_request,
    require_gateway_key,
)
from app.telemetry import TelemetryStore, TelemetryStoreError
from app.telemetry.store import (
    DashboardTelemetryEvent,
    TelemetryErrorCode,
    TelemetryResult,
    purge_expired_telemetry,
)
from rag.local_rag import LocalRAG, LocalRAGError
from tools.windows_automation import get_system_telemetry

PROJECT_ROOT = resource_root()
USER_DATA_ROOT = user_data_root()
logger = logging.getLogger(__name__)
telemetry_store = TelemetryStore(
    data_path("telemetry.sqlite3"),
    allowed_root=USER_DATA_ROOT,
)
load_dotenv(user_data_path(".env"))
provider_health_registry = ProviderHealthRegistry(
    ResilienceSettings.from_environment()
)
provider_quota_manager = ProviderQuotaManager()
litellm.turn_off_message_logging = True
litellm.set_verbose = False
ModelsConfigDependency = Annotated[ModelsConfig, Depends(load_models_config)]


class SettingsKeysUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gateway_token: str | None = None
    regenerate_gateway_token: bool = False
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    sambanova_api_key: str | None = None
    openrouter_api_key: str | None = None
    GROQ_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    SAMBANOVA_API_KEY: str | None = None
    OPENROUTER_API_KEY: str | None = None

    @model_validator(mode="after")
    def require_at_least_one_secret(self) -> "SettingsKeysUpdate":
        if (
            self.groq_api_key is not None
            and self.GROQ_API_KEY is not None
            and self.groq_api_key != self.GROQ_API_KEY
        ):
            raise ValueError("Provide only one value for the Groq credential.")
        if (
            self.gemini_api_key is not None
            and self.GEMINI_API_KEY is not None
            and self.gemini_api_key != self.GEMINI_API_KEY
        ):
            raise ValueError("Provide only one value for the Gemini credential.")
        if (
            self.sambanova_api_key is not None
            and self.SAMBANOVA_API_KEY is not None
            and self.sambanova_api_key != self.SAMBANOVA_API_KEY
        ):
            raise ValueError("Provide only one value for the SambaNova credential.")
        if (
            self.openrouter_api_key is not None
            and self.OPENROUTER_API_KEY is not None
            and self.openrouter_api_key != self.OPENROUTER_API_KEY
        ):
            raise ValueError("Provide only one value for the OpenRouter credential.")
        if self.regenerate_gateway_token and self.gateway_token is not None:
            raise ValueError("A gateway token cannot be supplied and regenerated together.")
        if (
            self.gateway_token is None
            and self.groq_api_key is None
            and self.GROQ_API_KEY is None
            and self.gemini_api_key is None
            and self.GEMINI_API_KEY is None
            and self.sambanova_api_key is None
            and self.SAMBANOVA_API_KEY is None
            and self.openrouter_api_key is None
            and self.OPENROUTER_API_KEY is None
            and not self.regenerate_gateway_token
        ):
            raise ValueError("Provide at least one credential to save.")
        return self


class SettingsKeysTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal[
        "gateway",
        "groq",
        "gemini",
        "sambanova",
        "openrouter",
        "ollama",
    ]
    api_key: str | None = Field(default=None, max_length=4096)


class RagIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=4096)


def _settings_keys_status() -> dict[str, bool]:
    return {
        "gateway_token": secret_is_configured("gateway_token"),
        "GROQ_API_KEY": secret_is_configured("GROQ_API_KEY"),
        "GEMINI_API_KEY": secret_is_configured("GEMINI_API_KEY"),
        "SAMBANOVA_API_KEY": secret_is_configured("SAMBANOVA_API_KEY"),
        "OPENROUTER_API_KEY": secret_is_configured("OPENROUTER_API_KEY"),
    }


def _ensure_gateway_token() -> None:
    try:
        token = get_keyring_secret("gateway_token")
        if token and token != "change-me":
            return
        set_secret("gateway_token", secrets.token_urlsafe(32))
    except SecretStoreUnavailable:
        logger.warning(
            "The gateway token could not be bootstrapped because the system "
            "credential store is unavailable.",
            exc_info=True,
        )


def _remove_retired_provider_credentials() -> None:
    try:
        remove_retired_credentials()
    except SecretStoreUnavailable:
        logger.warning(
            "A retired provider credential could not be removed from the "
            "Windows Credential Manager.",
            exc_info=True,
        )


def _key_status(name: str, *, reveal: bool) -> dict[str, Any]:
    try:
        keyring_value = get_keyring_secret(name)
    except SecretStoreUnavailable:
        keyring_value = None
    effective_value = keyring_value or get_secret(name)
    configured = secret_is_configured(name)
    status_data: dict[str, Any] = {
        "configured": configured,
        "masked": (
            f"****{effective_value[-4:]}"
            if configured and effective_value
            else None
        ),
    }
    if reveal:
        status_data["value"] = keyring_value or ""
    return status_data


def _probe_ollama(config: ModelsConfig) -> dict[str, Any]:
    base_url = config.rag.ollama_base_url.rstrip("/")
    if not is_loopback_url(base_url):
        return {
            "configured": False,
            "connected": False,
            "status": "invalid_url",
            "message": "A URL do Ollama deve apontar para localhost.",
            "latency_ms": None,
            "models": [],
        }

    started_at = perf_counter()
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=1.5)
    except httpx.TimeoutException:
        return {
            "configured": False,
            "connected": False,
            "status": "offline",
            "message": "Ollama não respondeu dentro do tempo limite.",
            "latency_ms": round((perf_counter() - started_at) * 1000, 1),
            "models": [],
        }
    except httpx.RequestError:
        return {
            "configured": False,
            "connected": False,
            "status": "offline",
            "message": "Ollama está offline. Inicie o serviço local para usá-lo.",
            "latency_ms": round((perf_counter() - started_at) * 1000, 1),
            "models": [],
        }

    latency_ms = round((perf_counter() - started_at) * 1000, 1)
    if response.is_error:
        return {
            "configured": False,
            "connected": False,
            "status": "error",
            "message": f"Ollama respondeu com HTTP {response.status_code}.",
            "latency_ms": latency_ms,
            "models": [],
        }

    try:
        payload = response.json()
    except ValueError:
        payload = {}
    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    if not isinstance(raw_models, list):
        raw_models = []
    models = [
        item["name"]
        for item in raw_models
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    return {
        "configured": bool(models),
        "connected": True,
        "status": "ok" if models else "no_models",
        "message": (
            f"Ollama ativo · {len(models)} modelo(s) disponível(is)."
            if models
            else "Ollama está ativo, mas nenhum modelo foi baixado."
        ),
        "latency_ms": latency_ms,
        "models": models,
    }


def _api_settings_keys(
    config: ModelsConfig,
    *,
    reveal: bool = False,
    reveal_name: str | None = None,
) -> dict[str, Any]:
    key_names = {
        "gateway_token": "gateway_token",
        "groq_api_key": "GROQ_API_KEY",
        "gemini_api_key": "GEMINI_API_KEY",
        "sambanova_api_key": "SAMBANOVA_API_KEY",
        "openrouter_api_key": "OPENROUTER_API_KEY",
    }
    keys: dict[str, Any] = {}
    for public_name, account_name in key_names.items():
        include_value = reveal and (
            reveal_name is None or reveal_name == public_name
        )
        keys[public_name] = _key_status(account_name, reveal=include_value)

    ollama = _probe_ollama(config)
    external_provider_active = any(
        provider.provider != "ollama"
        and provider.enabled
        and provider_credentials_available(provider)
        for provider in config.providers.values()
    )
    return {
        **keys,
        "ollama": ollama,
        "active_engine": external_provider_active or ollama["configured"],
        "keyring_available": keyring_is_available(),
    }


def _save_settings_keys(
    body: SettingsKeysUpdate,
    request: Request,
    response: Response,
) -> ModelsConfig:
    gateway_configured = secret_is_configured("gateway_token")
    if not gateway_configured and not is_same_origin_loopback_request(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Initial credential setup is only available to the local HUD.",
        )
    if (
        not gateway_configured
        and body.gateway_token is None
        and not body.regenerate_gateway_token
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The initial setup must include a gateway token.",
        )
    if not keyring_is_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The system credential store is unavailable.",
        )

    gateway_token = (
        secrets.token_urlsafe(32)
        if body.regenerate_gateway_token
        else body.gateway_token
    )
    groq_key = (
        body.groq_api_key
        if body.groq_api_key is not None
        else body.GROQ_API_KEY
    )
    gemini_key = (
        body.gemini_api_key
        if body.gemini_api_key is not None
        else body.GEMINI_API_KEY
    )
    sambanova_key = (
        body.sambanova_api_key
        if body.sambanova_api_key is not None
        else body.SAMBANOVA_API_KEY
    )
    openrouter_key = (
        body.openrouter_api_key
        if body.openrouter_api_key is not None
        else body.OPENROUTER_API_KEY
    )
    credentials = (
        ("GROQ_API_KEY", groq_key),
        ("GEMINI_API_KEY", gemini_key),
        ("SAMBANOVA_API_KEY", sambanova_key),
        ("OPENROUTER_API_KEY", openrouter_key),
        ("gateway_token", gateway_token),
    )
    try:
        for account_name, value in credentials:
            if value is not None:
                set_secret(account_name, value)
    except SecretStoreUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The system credential store could not save the supplied keys.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Credential values must be non-empty and within the supported size.",
        ) from exc

    if gateway_token is not None and is_same_origin_loopback_request(request):
        response.set_cookie(
            key=AUTO_LOGIN_COOKIE,
            value=gateway_token.strip(),
            max_age=12 * 60 * 60,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="strict",
            path="/",
        )

    return load_models_config()


async def _purge_expired_telemetry_on_startup() -> None:
    try:
        retention_days = get_telemetry_retention_days()
        await asyncio.to_thread(purge_expired_telemetry, retention_days)
    except Exception:
        logger.warning(
            "Telemetry retention cleanup failed during startup.",
            exc_info=True,
        )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    _ensure_gateway_token()
    _remove_retired_provider_credentials()
    application.state.telemetry_purge_task = asyncio.create_task(
        _purge_expired_telemetry_on_startup()
    )
    yield


app = FastAPI(
    dependencies=[Depends(require_gateway_key)],
    docs_url=None,
    openapi_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    arguments: str


class MessageToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: Literal["function"]
    function: ToolCallFunction


class ToolFunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    strict: bool | None = None


class ChatTool(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["function"]
    function: ToolFunctionDefinition


class ToolChoiceFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)


class NamedToolChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["function"]
    function: ToolChoiceFunction


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_usage: bool = False


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None
    name: str | None = None
    tool_call_id: str | None = Field(default=None, min_length=1)
    tool_calls: list[MessageToolCall] | None = None

    @field_validator("content", mode="before")
    @classmethod
    def normalize_content(cls, value: object) -> str | None:
        if value is None or isinstance(value, str):
            return value

        if not isinstance(value, list) or not value:
            raise ValueError(
                "Message content must be a string or a non-empty list of text parts."
            )

        text_parts: list[str] = []
        for part in value:
            if (
                not isinstance(part, dict)
                or set(part) != {"type", "text"}
                or part.get("type") != "text"
                or not isinstance(part.get("text"), str)
            ):
                raise ValueError(
                    "Each content part must contain only type='text' and string text."
                )
            text_parts.append(part["text"])

        return "".join(text_parts)

    @model_validator(mode="after")
    def validate_tool_message_fields(self) -> "ChatMessage":
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Only assistant messages may contain tool_calls.")
        if self.tool_call_id is not None and self.role != "tool":
            raise ValueError("tool_call_id is only valid on tool messages.")
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("Tool messages require tool_call_id.")
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError("Only assistant tool-call messages may omit content.")
        return self


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    stream_options: StreamOptions | None = None
    tools: list[ChatTool] | None = None
    tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None = None

    @model_validator(mode="after")
    def validate_tool_choice(self) -> "ChatCompletionRequest":
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires at least one tool.")
        return self


def openai_error(
    message: str,
    error_type: str,
    code: str,
    param: str | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


@app.exception_handler(RequestValidationError)
async def request_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    del request
    content_error = any(
        "content" in error.get("loc", ()) for error in exc.errors()
    )
    message = (
        "Message content must be a string or a non-empty list of text parts."
        if content_error
        else "The request payload is invalid."
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=openai_error(
            message,
            "invalid_request_error",
            "invalid_request",
        ),
    )


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    del request
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        content = exc.detail
    else:
        content = openai_error(
            str(exc.detail),
            "authentication_error"
            if exc.status_code == status.HTTP_401_UNAUTHORIZED
            else "service_unavailable",
            "authentication_error"
            if exc.status_code == status.HTTP_401_UNAUTHORIZED
            else "request_failed",
        )
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers=exc.headers,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/providers")
def health_providers(config: ModelsConfigDependency) -> dict[str, list[dict[str, Any]]]:
    providers: list[dict[str, Any]] = []
    for name, provider in config.providers.items():
        health = provider_health_registry.snapshot(name)
        quota = provider_quota_manager.snapshot(name, provider)
        enabled = provider.enabled
        credentials_available = provider_credentials_available(provider)
        providers.append(
            {
                "name": name,
                "provider": provider.provider,
                "model": provider.model,
                "tier": provider.tier,
                "data_classes": provider.data_classes,
                "status": (
                    "disabled"
                    if not enabled or not credentials_available
                    else health.status
                ),
                "availability": (
                    "ready"
                    if enabled and credentials_available
                    else "disabled"
                    if not enabled
                    else "missing_credentials"
                ),
                "consecutive_failures": health.consecutive_failures,
                "last_error": health.last_error,
                "cooldown_seconds_remaining": (
                    round(health.cooldown_seconds_remaining, 1)
                    if enabled and credentials_available
                    else 0.0
                ),
                "cooldown_expires_at": (
                    health.cooldown_expires_at.isoformat()
                    if (
                        enabled
                        and credentials_available
                        and health.cooldown_expires_at is not None
                    )
                    else None
                ),
                "quota": {
                    "requests_per_minute": {
                        "used": quota.minute_used,
                        "limit": quota.minute_limit,
                        "remaining": quota.minute_remaining,
                    },
                    "requests_per_day": {
                        "used": quota.day_used,
                        "limit": quota.day_limit,
                        "remaining": quota.day_remaining,
                    },
                    "max_tokens_per_request": provider.max_tokens_per_request,
                    "last_validated": (
                        provider.last_validated.isoformat()
                        if provider.last_validated is not None
                        else None
                    ),
                    "privacy_policy_approved": provider.privacy_policy_approved,
                },
            }
        )
    return {"providers": providers}


@app.get("/", include_in_schema=False)
def dashboard_root() -> RedirectResponse:
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def dashboard_ui() -> FileResponse:
    return FileResponse(
        resource_path("app", "ui", "index.html"),
        media_type="text/html",
    )


@app.get("/system/telemetry")
def system_telemetry() -> dict[str, Any]:
    return get_system_telemetry()


@app.post("/rag/index")
def index_rag_directory(
    body: RagIndexRequest,
    request: Request,
    config: ModelsConfigDependency,
) -> dict[str, int]:
    if not is_same_origin_loopback_request(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="RAG indexing is only available to the local HUD.",
        )
    rag = LocalRAG(
        embedding_model=config.rag.embedding_model,
        ollama_base_url=config.rag.ollama_base_url,
    )
    try:
        return rag.index_directory(Path(body.path))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except LocalRAGError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.get("/rag/status")
def rag_status() -> dict[str, int]:
    try:
        return {"total_chunks": LocalRAG().total_chunks()}
    except LocalRAGError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.post("/settings/keys/auto-login")
def settings_keys_auto_login(request: Request, response: Response) -> dict[str, Any]:
    if not is_same_origin_loopback_request(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Automatic authentication is only available to the local HUD.",
        )
    token = get_auto_login_token()
    response.set_cookie(
        key=AUTO_LOGIN_COOKIE,
        value=token,
        max_age=12 * 60 * 60,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )
    return {"authenticated": True, "token": token}


@app.get("/settings/keys/status")
def settings_keys_status() -> dict[str, bool]:
    return _settings_keys_status()


@app.get("/api/settings/keys")
def api_settings_keys(
    config: ModelsConfigDependency,
    reveal: bool = False,
    reveal_name: Literal["gateway_token", "groq_api_key", "gemini_api_key"] | None = None,
) -> dict[str, Any]:
    if reveal and not secret_is_configured("gateway_token"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Revealing credentials requires gateway authentication.",
        )
    return _api_settings_keys(config, reveal=reveal, reveal_name=reveal_name)


@app.post("/api/settings/keys")
def api_update_settings_keys(
    body: SettingsKeysUpdate,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    _save_settings_keys(body, request, response)
    return {
        "saved": _settings_keys_status(),
        "router_reloaded": True,
    }


def _connection_test_result(
    provider: str,
    status_text: Literal["ok", "error"],
    message: str,
    started_at: float,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "status": status_text,
        "message": message,
        "latency_ms": round((perf_counter() - started_at) * 1000, 1),
    }


def _test_settings_key(body: SettingsKeysTestRequest) -> dict[str, Any]:
    started_at = perf_counter()
    if body.provider == "gateway":
        supplied = (body.api_key or get_secret("gateway_token") or "").strip()
        stored = get_secret("gateway_token") or ""
        if supplied and secrets.compare_digest(supplied, stored):
            return _connection_test_result(
                "gateway",
                "ok",
                "Gateway local autenticado com sucesso.",
                started_at,
            )
        return _connection_test_result(
            "gateway",
            "error",
            "Token do Gateway ausente ou inválido.",
            started_at,
        )

    if body.provider == "ollama":
        result = _probe_ollama(load_models_config())
        connected = bool(result["connected"])
        message = result["message"]
        if connected and not result["configured"]:
            message = f"{message} Execute `ollama pull llama3.1:8b` para baixar um modelo."
        return {
            "provider": "ollama",
            "status": "ok" if connected else "error",
            "message": message,
            "latency_ms": result["latency_ms"],
        }

    account_name = {
        "groq": "GROQ_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "sambanova": "SAMBANOVA_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }[body.provider]
    api_key = (body.api_key or get_secret(account_name) or "").strip()
    if not api_key:
        return _connection_test_result(
            body.provider,
            "error",
            f"Configure uma chave {body.provider.title()} antes de testar.",
            started_at,
        )

    provider_urls = {
        "groq": "https://api.groq.com/openai/v1/models",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
        "sambanova": "https://api.sambanova.ai/v1/models",
        "openrouter": "https://openrouter.ai/api/v1/models",
    }
    url = provider_urls[body.provider]
    headers = (
        {"x-goog-api-key": api_key}
        if body.provider == "gemini"
        else {"Authorization": f"Bearer {api_key}"}
    )
    try:
        response = httpx.get(url, headers=headers, timeout=8.0)
    except httpx.TimeoutException:
        return _connection_test_result(
            body.provider,
            "error",
            "A conexão expirou. Verifique a rede e tente novamente.",
            started_at,
        )
    except httpx.RequestError:
        return _connection_test_result(
            body.provider,
            "error",
            "Não foi possível conectar ao provedor. Verifique a rede.",
            started_at,
        )
    if response.is_error:
        message = (
            "A chave foi recusada pelo provedor."
            if response.status_code in {401, 403}
            else f"O provedor respondeu com HTTP {response.status_code}."
        )
        return _connection_test_result(
            body.provider,
            "error",
            message,
            started_at,
        )
    return _connection_test_result(
        body.provider,
        "ok",
        f"Conexão com {body.provider.title()} validada.",
        started_at,
    )


@app.post("/api/settings/keys/test")
def api_test_settings_key_endpoint(
    body: SettingsKeysTestRequest,
) -> dict[str, Any]:
    return _test_settings_key(body)


@app.post("/settings/keys")
def update_settings_keys(
    body: SettingsKeysUpdate,
    request: Request,
    response: Response,
) -> dict[str, bool]:
    _save_settings_keys(body, request, response)
    return _settings_keys_status()


@app.get("/v1/models")
def list_models(config: ModelsConfigDependency) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": alias, "object": "model", "created": 0, "owned_by": "orquestrador"}
            for alias in config.aliases
        ],
    }


def get_pipeline_supervisor() -> PipelineSupervisor:
    return PipelineSupervisor(user_data_path(".context", "runs"))


@lru_cache(maxsize=1)
def get_assistant_memory_store() -> AssistantMemoryStore:
    return AssistantMemoryStore(
        data_path("assistant_memory.sqlite3"),
        allowed_root=USER_DATA_ROOT,
    )


@lru_cache(maxsize=1)
def get_approved_facts_store() -> ApprovedFactsStore:
    return ApprovedFactsStore(
        user_data_path(".context", "memory", "facts.json"),
        allowed_root=USER_DATA_ROOT,
    )


def get_assistant_service(
    config: ModelsConfigDependency,
    supervisor: Annotated[
        PipelineSupervisor,
        Depends(get_pipeline_supervisor),
    ],
) -> AssistantService:
    return AssistantService(
        config,
        provider_health_registry,
        provider_quota_manager,
        get_assistant_memory_store(),
        get_approved_facts_store(),
        supervisor,
    )


def _assistant_error_response(exc: AssistantServiceError) -> HTTPException:
    code = (
        "assistant_quota_exhausted"
        if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        else "assistant_action_conflict"
        if exc.status_code == status.HTTP_409_CONFLICT
        else "assistant_provider_unavailable"
        if exc.status_code in {
            status.HTTP_502_BAD_GATEWAY,
            status.HTTP_503_SERVICE_UNAVAILABLE,
        }
        else "assistant_request_failed"
    )
    error_type = (
        "rate_limit_error"
        if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        else "invalid_request_error"
        if exc.status_code == status.HTTP_409_CONFLICT
        else "service_unavailable"
    )
    return HTTPException(
        status_code=exc.status_code,
        detail=openai_error(str(exc), error_type, code),
    )


@app.post("/api/assistant/chat", response_model=AssistantChatResponse)
def assistant_chat(
    body: AssistantChatRequest,
    assistant: Annotated[AssistantService, Depends(get_assistant_service)],
) -> AssistantChatResponse:
    try:
        return assistant.chat(body)
    except AssistantServiceError as exc:
        raise _assistant_error_response(exc) from exc
    except AssistantMemoryError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "Assistant memory is unavailable.",
                "service_unavailable",
                "assistant_memory_unavailable",
            ),
        ) from exc


@app.get(
    "/api/assistant/status/{session_id}",
    response_model=AssistantExecutionStatus,
)
def assistant_execution_status(
    session_id: SessionId,
    assistant: Annotated[AssistantService, Depends(get_assistant_service)],
) -> AssistantExecutionStatus:
    return assistant.get_execution_status(session_id)


@app.get(
    "/api/assistant/sessions/{session_id}",
    response_model=AssistantSessionResponse,
)
def assistant_session(
    session_id: SessionId,
    assistant: Annotated[AssistantService, Depends(get_assistant_service)],
) -> AssistantSessionResponse:
    try:
        return assistant.get_session(session_id)
    except AssistantMemoryError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "Assistant memory is unavailable.",
                "service_unavailable",
                "assistant_memory_unavailable",
            ),
        ) from exc


@app.post(
    "/api/assistant/actions/{action_id}/confirm",
    response_model=AssistantActionConfirmationResponse,
)
def confirm_assistant_action(
    action_id: str,
    decision: AssistantActionDecision,
    assistant: Annotated[AssistantService, Depends(get_assistant_service)],
) -> AssistantActionConfirmationResponse:
    try:
        return assistant.confirm_action(action_id, approved=decision.approved)
    except AssistantServiceError as exc:
        raise _assistant_error_response(exc) from exc
    except (AssistantMemoryError, PendingActionConflictError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "Assistant action state is unavailable.",
                "service_unavailable",
                "assistant_action_unavailable",
            ),
        ) from exc
    except PipelineStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "The approved Pipeline task could not be completed.",
                "service_unavailable",
                "assistant_pipeline_unavailable",
            ),
        ) from exc


def _voice_http_error(exc: VoiceEngineUnavailable) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={
            **openai_error(
                str(exc),
                "service_unavailable",
                exc.code,
            ),
            "fallback": exc.fallback,
        },
    )


def _audio_file_chunks(path: Path) -> Iterator[bytes]:
    try:
        with path.open("rb") as audio_file:
            while chunk := audio_file.read(64 * 1024):
                yield chunk
    finally:
        cleanup_audio_temp_file(path)


@app.post("/api/voice/speak")
async def speak_text(body: VoiceSpeakRequest) -> StreamingResponse:
    temporary_path = create_audio_temp_file(".mp3")
    try:
        voice_config = configured_voice()
        voice_name = body.voice or voice_config.tts_name
        await synthesize_edge_tts(
            body.text,
            voice_name,
            temporary_path,
            data_class=body.data_class,
        )
    except VoiceEngineUnavailable as exc:
        cleanup_audio_temp_file(temporary_path)
        raise _voice_http_error(exc) from exc

    return StreamingResponse(
        _audio_file_chunks(temporary_path),
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'inline; filename="ultron-response.mp3"',
            "X-Voice-Engine": "edge_tts",
        },
        background=BackgroundTask(cleanup_audio_temp_file, temporary_path),
    )


@app.post("/api/voice/transcribe", response_model=VoiceTranscribeResponse)
async def transcribe_voice(
    audio: Annotated[UploadFile, File()],
) -> VoiceTranscribeResponse:
    temporary_path: Path | None = None
    try:
        suffix = audio_suffix_for_content_type(audio.content_type)
        voice_config = configured_voice()
        if voice_config.stt_engine != "faster_whisper":
            raise VoiceEngineUnavailable(
                "Backend speech recognition is disabled.",
                code="browser_stt_selected",
                fallback="Use SpeechRecognition in the browser.",
            )

        audio_bytes = await audio.read(MAX_AUDIO_UPLOAD_BYTES + 1)
        if not audio_bytes:
            raise VoiceEngineUnavailable(
                "The uploaded audio is empty.",
                code="empty_audio",
                fallback="Record or select a non-empty WAV, WEBM or MP3 file.",
                status_code=400,
            )
        if len(audio_bytes) > MAX_AUDIO_UPLOAD_BYTES:
            raise VoiceEngineUnavailable(
                "The audio upload exceeds the 10 MB limit.",
                code="audio_too_large",
                fallback="Use a shorter or smaller audio file.",
                status_code=413,
            )

        temporary_path = create_audio_temp_file(suffix)
        try:
            temporary_path.write_bytes(audio_bytes)
        except OSError as exc:
            raise VoiceEngineUnavailable(
                "The temporary audio file could not be written.",
                code="audio_temp_write_failed",
                fallback="Check local temporary-file permissions.",
            ) from exc

        transcript = await asyncio.to_thread(
            transcribe_local_audio,
            temporary_path,
        )
        return VoiceTranscribeResponse(text=transcript)
    except VoiceEngineUnavailable as exc:
        raise _voice_http_error(exc) from exc
    finally:
        try:
            if temporary_path is not None:
                cleanup_audio_temp_file(temporary_path)
        finally:
            await audio.close()


@app.get("/api/dashboard/status")
def dashboard_status(
    config: ModelsConfigDependency,
    supervisor: Annotated[
        PipelineSupervisor,
        Depends(get_pipeline_supervisor),
    ],
) -> dict[str, Any]:
    try:
        recent_telemetry: list[DashboardTelemetryEvent] = (
            telemetry_store.list_recent_events(limit=20)
        )
        pipeline_runs = supervisor.list_dashboard_runs(limit=20)
    except TelemetryStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "Dashboard telemetry is unavailable.",
                "service_unavailable",
                "dashboard_telemetry_unavailable",
            ),
        ) from exc
    except PipelineStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "Pipeline run history is unavailable.",
                "service_unavailable",
                "pipeline_history_unavailable",
            ),
        ) from exc

    return {
        "providers": health_providers(config)["providers"],
        "recent_telemetry": [
            event.model_dump(mode="json") for event in recent_telemetry
        ],
        "pipeline_runs": pipeline_runs,
    }


@app.post("/pipeline/run", response_model=PipelineRunResponse)
def run_initial_pipeline(
    body: PipelineRunRequest,
    config: ModelsConfigDependency,
    supervisor: Annotated[
        PipelineSupervisor,
        Depends(get_pipeline_supervisor),
    ],
) -> PipelineRunResponse:
    return supervisor.run_initial_pipeline(
        body.task_spec,
        config,
        provider_health_registry,
        provider_quota_manager,
        gate1_alias=body.gate1_alias,
        gate2_alias=body.gate2_alias,
        sandbox_config=body.sandbox_config,
        workspace_root=workspace_root(),
    )


@app.post(
    "/pipeline/runs/{run_id}/approve",
    response_model=PipelineApprovalResponse,
)
def approve_pipeline_run(
    run_id: str,
    decision: ApprovalDecision,
    supervisor: Annotated[
        PipelineSupervisor,
        Depends(get_pipeline_supervisor),
    ],
) -> PipelineApprovalResponse:
    try:
        return supervisor.record_approval(run_id, decision)
    except PipelineApprovalConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=openai_error(
                str(exc),
                "invalid_request_error",
                "approval_state_conflict",
            ),
        ) from exc
    except PipelineRunNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=openai_error(
                "The pipeline run does not exist.",
                "invalid_request_error",
                "pipeline_run_not_found",
            ),
        ) from exc
    except PipelineStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=openai_error(
                "The pipeline state could not be updated.",
                "service_unavailable",
                "pipeline_state_unavailable",
            ),
        ) from exc


def _usage_token_counts(usage: object) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {}
    return {
        field: usage[field]
        for field in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(usage.get(field)) is int and usage[field] >= 0
    }


def _telemetry_error_response() -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=openai_error(
            "Operational telemetry is unavailable; the request cannot be completed.",
            "service_unavailable",
            "telemetry_unavailable",
        ),
    )


def _quota_blocked_response() -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=openai_error(
            "All eligible providers have exhausted their configured quotas.",
            "rate_limit_error",
            "BLOQUEADA_POR_COTA",
        ),
    )


def _record_telemetry_result(
    event_id: int,
    started_at: float,
    event_status: Literal["success", "error"],
    error_code: TelemetryErrorCode | None = None,
    token_counts: dict[str, int] | None = None,
    attempts: int = 1,
    provider: str | None = None,
    model: str | None = None,
) -> bool:
    try:
        telemetry_store.finish_event(
            event_id,
            TelemetryResult(
                latency_ms=max(0, int((perf_counter() - started_at) * 1000)),
                status=event_status,
                attempts=attempts,
                error_code=error_code,
                **(token_counts or {}),
            ),
            provider=provider,
            model=model,
        )
    except TelemetryStoreError:
        return False
    return True


def _stream_chat_chunks(
    response: Iterable[Any],
    model_alias: str,
    event_id: int,
    started_at: float,
    provider_name: str,
    provider: str,
    model: str,
    attempts: int,
) -> Iterator[str]:
    stream_id = f"chatcmpl-{uuid4().hex}"
    created = int(time())
    event_status: Literal["success", "error"] = "error"
    error_code: TelemetryErrorCode | None = "invalid_provider_response"
    provider_failure: str | None = None
    token_counts: dict[str, int] = {}
    telemetry_failed = False
    try:
        for chunk in response:
            if isinstance(chunk, dict):
                payload = dict(chunk)
            elif hasattr(chunk, "model_dump"):
                payload = chunk.model_dump(exclude_none=True, mode="json")
            elif hasattr(chunk, "dict"):
                payload = chunk.dict(exclude_none=True)
            else:
                raise TypeError("The model provider returned an invalid stream chunk.")
            if not isinstance(payload, dict):
                raise TypeError("The model provider returned an invalid stream chunk.")

            payload.setdefault("id", stream_id)
            payload.setdefault("object", "chat.completion.chunk")
            payload.setdefault("created", created)
            payload["model"] = model_alias
            token_counts.update(_usage_token_counts(payload.get("usage")))
            yield f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"
        event_status = "success"
        error_code = None
    except GeneratorExit:
        error_code = "stream_interrupted"
        raise
    except (ProviderAPIError, litellm.exceptions.APIError) as exc:
        error_code = "provider_unavailable"
        provider_failure = sanitized_provider_error_code(exc)
        error = openai_error(
            "The local model provider is unavailable.",
            "service_unavailable",
            "provider_unavailable",
        )
        yield f"data: {json.dumps(error, separators=(',', ':'))}\n\n"
    except (TimeoutError, ConnectionError, OSError) as exc:
        error_code = "provider_unavailable"
        provider_failure = sanitized_provider_error_code(exc)
        error = openai_error(
            "The local model provider is unavailable.",
            "service_unavailable",
            "provider_unavailable",
        )
        yield f"data: {json.dumps(error, separators=(',', ':'))}\n\n"
    except (TypeError, ValueError, RuntimeError):
        error_code = "invalid_provider_response"
        provider_failure = "invalid_response"
        error = openai_error(
            "The model provider returned an invalid response.",
            "provider_error",
            "invalid_provider_response",
        )
        yield f"data: {json.dumps(error, separators=(',', ':'))}\n\n"
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except (ProviderAPIError, litellm.exceptions.APIError) as exc:
                event_status = "error"
                error_code = "provider_unavailable"
                provider_failure = sanitized_provider_error_code(exc)
            except (OSError, RuntimeError, TypeError, ValueError):
                event_status = "error"
                error_code = "invalid_provider_response"
                provider_failure = "invalid_response"
        if event_status == "success":
            provider_health_registry.record_success(provider_name)
        elif provider_failure is not None:
            provider_health_registry.record_failure(
                provider_name,
                provider_failure,
            )
        telemetry_failed = not _record_telemetry_result(
            event_id,
            started_at,
            event_status,
            error_code,
            token_counts,
            attempts=attempts,
            provider=provider,
            model=model,
        )
    if telemetry_failed:
        error = openai_error(
            "Operational telemetry could not be recorded.",
            "service_unavailable",
            "telemetry_unavailable",
        )
        yield f"data: {json.dumps(error, separators=(',', ':'))}\n\n"
    yield "data: [DONE]\n\n"


def _build_completion_options(
    body: ChatCompletionRequest,
    candidate: ProviderCandidate,
    messages: list[dict[str, Any]],
    provider_config: ProviderConfig,
) -> dict[str, Any]:
    target = candidate.target
    uses_tools = bool(body.tools) or any(
        message.tool_calls for message in body.messages
    )
    provider_model = (
        f"ollama_chat/{target.model}"
        if target.provider == "ollama" and uses_tools
        else f"{target.provider}/{target.model}"
    )
    options: dict[str, Any] = {
        "model": provider_model,
        "messages": messages,
        "api_base": target.base_url,
        "stream": body.stream,
        "timeout": 60.0,
    }
    if target.provider == "ollama":
        options["extra_body"] = {"options": {"num_gpu": 0}}
    api_key = provider_api_key(provider_config)
    if api_key is not None:
        options["api_key"] = api_key
    if body.temperature is not None:
        options["temperature"] = body.temperature
    options["max_tokens"] = (
        body.max_tokens
        if body.max_tokens is not None
        else provider_config.max_tokens_per_request
    )
    if body.reasoning_effort is not None and target.provider != "ollama":
        options["reasoning_effort"] = body.reasoning_effort
    if body.tools is not None:
        options["tools"] = [
            tool.model_dump(exclude_none=True) for tool in body.tools
        ]
    if body.tool_choice is not None:
        options["tool_choice"] = (
            body.tool_choice.model_dump(exclude_none=True)
            if isinstance(body.tool_choice, NamedToolChoice)
            else body.tool_choice
        )
    if body.stream_options is not None and body.stream:
        options["stream_options"] = body.stream_options.model_dump(exclude_none=True)
    return options


def _call_provider_completion(
    body: ChatCompletionRequest,
    candidate: ProviderCandidate,
    messages: list[dict[str, Any]],
    config: ModelsConfig,
) -> Any:
    provider_config = config.providers[candidate.name]
    try:
        return litellm.completion(
            **_build_completion_options(
                body,
                candidate,
                messages,
                provider_config,
            )
        )
    except Exception as exc:
        safe_message = str(exc)
        api_key = provider_api_key(provider_config)
        if api_key:
            safe_message = safe_message.replace(api_key, "[REDACTED]")
        for message in messages:
            content = message.get("content")
            if isinstance(content, str) and content:
                safe_message = safe_message.replace(content, "[REDACTED]")
        logger.warning(
            "Provider %s failed (%s): %s",
            candidate.name,
            type(exc).__name__,
            safe_message,
        )
        raise


@app.post("/v1/chat/completions", response_model=None)
def create_chat_completion(
    body: ChatCompletionRequest,
    config: ModelsConfigDependency,
    http_response: Response,
    x_data_class: Annotated[str | None, Header(alias="X-Data-Class")] = None,
) -> dict[str, Any] | JSONResponse | StreamingResponse:
    data_class: DataClass = (
        x_data_class
        if x_data_class in {"public", "internal", "private"}
        else "private"
    )

    try:
        available_candidates = prepare_gateway_candidates(
            config,
            body.model,
            data_class,
            provider_health_registry,
            provider_quota_manager,
            max_tokens=body.max_tokens,
        )
    except NoAvailableProviderError:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=openai_error(
                "All eligible providers are currently in cooldown.",
                "service_unavailable",
                "provider_cooldown",
            ),
        )
    except QuotaExceededError:
        return _quota_blocked_response()

    messages: list[dict[str, Any]] = []
    for message in body.messages:
        serialized_message = message.model_dump(exclude_none=True)
        if message.role == "assistant" and message.tool_calls and message.content is None:
            serialized_message["content"] = None
        messages.append(serialized_message)

    initial_candidate = available_candidates[0]
    try:
        event_id = telemetry_store.start_event(
            provider=initial_candidate.target.provider,
            model=initial_candidate.target.model,
            alias=body.model,
            data_class=data_class,
        )
    except TelemetryStoreError:
        return _telemetry_error_response()
    started_at = perf_counter()

    try:
        result = invoke_gateway_candidates(
            available_candidates,
            lambda candidate: _call_provider_completion(
                body,
                candidate,
                messages,
                config,
            ),
            config,
            provider_health_registry,
            provider_quota_manager,
            defer_success=body.stream,
        )
    except QuotaExceededError:
        if not _record_telemetry_result(
            event_id,
            started_at,
            "error",
            "provider_unavailable",
            attempts=1,
            provider=initial_candidate.target.provider,
            model=initial_candidate.target.model,
        ):
            return _telemetry_error_response()
        return _quota_blocked_response()
    except NoAvailableProviderError:
        if not _record_telemetry_result(
            event_id,
            started_at,
            "error",
            "provider_unavailable",
            attempts=1,
            provider=initial_candidate.target.provider,
            model=initial_candidate.target.model,
        ):
            return _telemetry_error_response()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=openai_error(
                "All eligible providers are currently in cooldown.",
                "service_unavailable",
                "provider_cooldown",
            ),
        )
    if result.error is not None or result.response is None:
        if not _record_telemetry_result(
            event_id,
            started_at,
            "error",
            "provider_unavailable",
            attempts=result.attempts,
            provider=result.candidate.target.provider,
            model=result.candidate.target.model,
        ):
            return _telemetry_error_response()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=openai_error(
                "Eligible providers could not complete the request.",
                "service_unavailable",
                "provider_unavailable",
            ),
        )

    provider_response = result.response
    http_response.headers["X-Provider-Name"] = result.candidate.target.provider
    http_response.headers["X-Provider-Model"] = result.candidate.target.model
    if body.stream:
        return StreamingResponse(
            _stream_chat_chunks(
                provider_response,
                body.model,
                event_id,
                started_at,
                result.candidate.name,
                result.candidate.target.provider,
                result.candidate.target.model,
                result.attempts,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Provider-Name": result.candidate.target.provider,
                "X-Provider-Model": result.candidate.target.model,
            },
        )

    response_data = (
        provider_response.model_dump(exclude_none=True)
        if hasattr(provider_response, "model_dump")
        else provider_response
    )
    choices = response_data.get("choices", []) if isinstance(response_data, dict) else []
    if not isinstance(choices, list) or not choices:
        provider_health_registry.record_failure(
            result.candidate.name,
            "invalid_response",
        )
        if not _record_telemetry_result(
            event_id,
            started_at,
            "error",
            "invalid_provider_response",
            attempts=result.attempts,
            provider=result.candidate.target.provider,
            model=result.candidate.target.model,
        ):
            return _telemetry_error_response()
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=openai_error(
                "The model provider returned an invalid response.",
                "provider_error",
                "invalid_provider_response",
            ),
        )

    if not _record_telemetry_result(
        event_id,
        started_at,
        "success",
        token_counts=_usage_token_counts(response_data.get("usage")),
        attempts=result.attempts,
        provider=result.candidate.target.provider,
        model=result.candidate.target.model,
    ):
        return _telemetry_error_response()

    return {
        "id": response_data.get("id", f"chatcmpl-{uuid4().hex}"),
        "object": "chat.completion",
        "created": response_data.get("created", int(time())),
        "model": body.model,
        "choices": choices,
        "usage": response_data.get("usage"),
    }
