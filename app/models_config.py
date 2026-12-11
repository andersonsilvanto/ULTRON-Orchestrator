import os
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from app.paths import ensure_models_config_file, project_root
from app.secrets_manager import get_secret

DEFAULT_TELEMETRY_RETENTION_DAYS = 30
_PRIMARY_CLOUD_CANDIDATES = (
    "gemini_flash",
    "groq_llama",
    "sambanova_oss",
    "openrouter_llama",
)

Tier = Literal["T1", "T2", "T3"]
DataClass = Literal["public", "internal", "private"]

TIER_RANK: dict[str, int] = {"T1": 3, "T2": 2, "T3": 1}
PROJECT_ROOT = project_root()
MODELS_CONFIG_PATH = ensure_models_config_file()


def get_telemetry_retention_days() -> int:
    value = os.getenv(
        "TELEMETRY_RETENTION_DAYS",
        str(DEFAULT_TELEMETRY_RETENTION_DAYS),
    )
    try:
        retention_days = int(value)
    except ValueError as exc:
        raise ValueError("TELEMETRY_RETENTION_DAYS must be a positive integer.") from exc
    if retention_days <= 0:
        raise ValueError("TELEMETRY_RETENTION_DAYS must be a positive integer.")
    return retention_days


class AliasConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_tier: Tier
    candidates: list[str] = Field(default_factory=list)


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    base_url: str
    api_key_env: str | None = Field(
        default=None,
        pattern=r"^[A-Z][A-Z0-9_]{0,127}$",
    )
    tier: Tier
    data_classes: list[DataClass] = Field(default_factory=list)
    enabled: bool = False
    rpm_limit: int = Field(default=60, gt=0)
    rpd_limit: int = Field(default=1000, gt=0)
    max_tokens_per_request: int = Field(default=4096, gt=0)
    last_validated: date | None = None
    privacy_policy_approved: bool = False


class RagConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    embedding_model: str = Field(
        default="nomic-embed-text",
        min_length=1,
        max_length=128,
    )
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        min_length=1,
        max_length=512,
    )


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aliases: dict[str, AliasConfig] = Field(default_factory=dict)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    rag: RagConfig = Field(default_factory=RagConfig)


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tts_engine: Literal["edge_tts", "browser"] = "edge_tts"
    tts_name: str = Field(
        default="pt-BR-AntonioNeural",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9-]+$",
    )
    stt_engine: Literal["browser", "faster_whisper"] = "browser"


def load_voice_config() -> VoiceConfig:
    return VoiceConfig(
        tts_engine=os.getenv("VOICE_TTS_ENGINE", "edge_tts").strip().lower(),
        tts_name=os.getenv("VOICE_TTS_NAME", "pt-BR-AntonioNeural").strip(),
        stt_engine=os.getenv("VOICE_STT_ENGINE", "browser").strip().lower(),
    )


def provider_credentials_available(provider: ProviderConfig) -> bool:
    return provider.api_key_env is None or bool(
        (get_secret(provider.api_key_env) or "").strip()
    )


def provider_api_key(provider: ProviderConfig) -> str | None:
    if provider.api_key_env is None:
        return None
    return get_secret(provider.api_key_env)


def _migrate_legacy_provider_config(raw_config: Any) -> Any:
    if not isinstance(raw_config, dict):
        return raw_config
    providers = raw_config.get("providers")
    if not isinstance(providers, dict):
        return raw_config

    retired_cerebras = "cerebras_llama" in providers
    if retired_cerebras:
        providers.pop("cerebras_llama")
        providers.setdefault(
            "sambanova_oss",
            {
                "provider": "sambanova",
                "model": "gpt-oss-120b",
                "base_url": "https://api.sambanova.ai/v1",
                "api_key_env": "SAMBANOVA_API_KEY",
                "tier": "T1",
                "data_classes": ["public", "internal"],
                "enabled": False,
                "privacy_policy_approved": False,
            },
        )

    gemini = providers.get("gemini_flash")
    gemini_model_migrated = False
    if isinstance(gemini, dict):
        if gemini.get("model") == "gemini-2.5-flash":
            gemini["model"] = "gemini-3.5-flash-lite"
            gemini_model_migrated = True
        if retired_cerebras:
            gemini["data_classes"] = ["public", "internal", "private"]
            gemini["enabled"] = True
            gemini["privacy_policy_approved"] = True

    if retired_cerebras or gemini_model_migrated:
        openrouter = providers.get("openrouter_llama")
        if isinstance(openrouter, dict):
            data_classes = openrouter.get("data_classes")
            if isinstance(data_classes, list) and "internal" not in data_classes:
                data_classes.append("internal")

    if retired_cerebras:
        aliases = raw_config.get("aliases")
        if isinstance(aliases, dict):
            candidates = [
                name for name in _PRIMARY_CLOUD_CANDIDATES if name in providers
            ]
            for alias_name in ("assistente", "jarvis", "rapido", "raciocinio"):
                alias = aliases.get(alias_name)
                if isinstance(alias, dict):
                    alias["candidates"] = candidates.copy()
    return raw_config


def load_models_config(path: Path | None = None) -> ModelsConfig:
    config_path = path or ensure_models_config_file()
    with config_path.open(encoding="utf-8") as config_file:
        raw_config = _migrate_legacy_provider_config(yaml.safe_load(config_file))
    config = ModelsConfig.model_validate(raw_config)
    for provider in config.providers.values():
        if (
            provider.api_key_env
            in {
                "GROQ_API_KEY",
                "GEMINI_API_KEY",
                "SAMBANOVA_API_KEY",
                "OPENROUTER_API_KEY",
            }
            and provider_credentials_available(provider)
        ):
            provider.enabled = True
            provider.privacy_policy_approved = True
    return config
