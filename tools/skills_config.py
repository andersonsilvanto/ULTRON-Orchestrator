from typing import TypedDict

import yaml

from app.paths import resource_path, resource_root

PROJECT_ROOT = resource_root()
SKILLS_CONFIG_PATH = resource_path("config", "skills.yaml")
_SUPPORTED_ACTIONS = frozenset(
    {
        "get_system_metrics",
        "get_system_telemetry",
        "open_app",
        "open_url",
        "search_youtube",
        "set_system_volume",
    }
)


class SkillsConfig(TypedDict):
    allowed_actions: frozenset[str]
    allowed_web_domains: frozenset[str]
    applications: dict[str, tuple[str, ...]]


class SkillsConfigError(RuntimeError):
    """Raised when the local skills allowlist is missing or invalid."""


def load_skills_config() -> SkillsConfig:
    try:
        raw_config = yaml.safe_load(SKILLS_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SkillsConfigError(
            "The local skills allowlist could not be loaded."
        ) from exc

    if not isinstance(raw_config, dict):
        raise SkillsConfigError("The local skills allowlist must be a YAML mapping.")

    allowed_actions = raw_config.get("allowed_actions")
    allowed_domains = raw_config.get("allowed_web_domains")
    applications = raw_config.get("applications")
    if (
        not isinstance(allowed_actions, list)
        or not all(isinstance(action, str) and action for action in allowed_actions)
        or not set(allowed_actions) <= _SUPPORTED_ACTIONS
        or not isinstance(allowed_domains, list)
        or not all(isinstance(domain, str) and domain for domain in allowed_domains)
        or not isinstance(applications, dict)
        or not all(
            isinstance(alias, str)
            and alias
            and isinstance(entry, dict)
            and isinstance(entry.get("command"), list)
            and entry["command"]
            and all(isinstance(part, str) and part for part in entry["command"])
            for alias, entry in applications.items()
        )
    ):
        raise SkillsConfigError("The local skills allowlist has an invalid shape.")

    return {
        "allowed_actions": frozenset(allowed_actions),
        "allowed_web_domains": frozenset(
            domain.casefold() for domain in allowed_domains
        ),
        "applications": {
            alias.casefold(): tuple(entry["command"])
            for alias, entry in applications.items()
        },
    }
