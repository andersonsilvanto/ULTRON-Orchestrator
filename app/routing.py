from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlparse

from fastapi import HTTPException, status

from app.models_config import (
    TIER_RANK,
    DataClass,
    ModelsConfig,
    Tier,
    provider_credentials_available,
)


def is_loopback_url(url: str) -> bool:
    try:
        parsed_url = urlparse(url)
        if (
            parsed_url.scheme not in {"http", "https"}
            or parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.path not in {"", "/"}
            or parsed_url.query
            or parsed_url.fragment
        ):
            return False
        if parsed_url.port == 0:
            return False
        hostname = parsed_url.hostname
        if hostname is None:
            return False
        if hostname.casefold() == "localhost":
            return True
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class RouteTarget:
    provider: str
    model: str
    base_url: str


@dataclass(frozen=True)
class ProviderCandidate:
    name: str
    target: RouteTarget


def eligible_candidates(
    config: ModelsConfig,
    alias: str,
    data_class: DataClass,
    min_tier: Tier | None = None,
) -> list[ProviderCandidate]:
    alias_config = config.aliases.get(alias)
    if alias_config is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": {
                    "message": "The requested model does not exist.",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }
            },
        )

    candidates: list[ProviderCandidate] = []
    required_tier_rank = max(
        TIER_RANK[alias_config.min_tier],
        TIER_RANK[min_tier or alias_config.min_tier],
    )
    for candidate_name in alias_config.candidates:
        provider = config.providers.get(candidate_name)
        if (
            provider is not None
            and provider.enabled
            and provider.privacy_policy_approved
            and provider_credentials_available(provider)
            and (
                data_class != "private"
                or (
                    provider.provider == "ollama"
                    and is_loopback_url(provider.base_url)
                )
            )
            and data_class in provider.data_classes
            and TIER_RANK[provider.tier] >= required_tier_rank
        ):
            candidates.append(
                ProviderCandidate(
                    name=candidate_name,
                    target=RouteTarget(
                        provider=provider.provider,
                        model=provider.model,
                        base_url=provider.base_url,
                    ),
                )
            )

    if candidates:
        return candidates

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "error": {
                "message": (
                    "No provider satisfies the requested data class and minimum tier."
                ),
                "type": "service_unavailable",
                "param": "model",
                "code": "model_unavailable",
            }
        },
    )


def resolve_alias(
    config: ModelsConfig,
    alias: str,
    data_class: DataClass,
) -> RouteTarget:
    return eligible_candidates(config, alias, data_class)[0].target
