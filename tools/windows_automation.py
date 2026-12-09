import os
import subprocess
import webbrowser
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

import psutil
from pydantic import Field

from tools.guardrails import GuardrailViolation, validate_web_domain
from tools.registry import register_tool
from tools.skills_config import load_skills_config

_BYTES_PER_GIB = 1024**3
AppAlias = Literal["vscode", "explorer", "terminal", "notepad", "calculator"]


def build_youtube_search_url(query: str) -> str:
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("A YouTube search query cannot be empty.")
    if len(normalized_query) > 512:
        raise ValueError("A YouTube search query cannot exceed 512 characters.")
    return (
        "https://www.youtube.com/results?"
        f"{urlencode({'search_query': normalized_query})}"
    )


def _require_allowed_action(action: str) -> dict[str, Any]:
    config = load_skills_config()
    if action not in config["allowed_actions"]:
        raise GuardrailViolation(f"The action {action!r} is not allowlisted.")
    return config


@register_tool
def search_youtube(
    query: Annotated[str, Field(min_length=1, max_length=512)],
) -> dict[str, bool]:
    """Search YouTube for the requested phrase by opening its results page in the default browser."""
    config = _require_allowed_action("search_youtube")
    url = build_youtube_search_url(query)
    validate_web_domain(url, allowed_domains=config["allowed_web_domains"])
    if not webbrowser.open(url):
        raise RuntimeError("The default browser could not open the YouTube results.")
    return {"opened": True}


@register_tool
def open_app(app_alias: AppAlias) -> dict[str, bool | str]:
    """Launch one explicitly allowlisted Windows application by alias; never accepts a shell command."""
    config = _require_allowed_action("open_app")
    command = config["applications"].get(app_alias.casefold())
    if command is None:
        raise GuardrailViolation("The requested local application is not allowlisted.")

    subprocess.Popen(
        list(command),
        shell=False,
        close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return {"app_alias": app_alias, "started": True}


@register_tool
def get_system_telemetry() -> dict[str, Any]:
    """Read CPU, RAM, system-disk, and battery status for local HUD indicators."""
    _require_allowed_action("get_system_telemetry")
    memory = psutil.virtual_memory()
    disk_root = Path.home().anchor or os.path.abspath(os.sep)
    disk = psutil.disk_usage(disk_root)
    battery = psutil.sensors_battery()
    battery_status: dict[str, float | bool | None] = {
        "available": battery is not None,
        "percent": round(battery.percent, 2) if battery is not None else None,
        "plugged": battery.power_plugged if battery is not None else None,
    }
    return {
        "cpu": {"percent": round(psutil.cpu_percent(interval=0.1), 2)},
        "memory": {
            "used_gb": round(memory.used / _BYTES_PER_GIB, 2),
            "total_gb": round(memory.total / _BYTES_PER_GIB, 2),
            "percent": round(memory.percent, 2),
        },
        "disk": {
            "used_gb": round(disk.used / _BYTES_PER_GIB, 2),
            "total_gb": round(disk.total / _BYTES_PER_GIB, 2),
            "free_gb": round(disk.free / _BYTES_PER_GIB, 2),
            "percent": round(disk.percent, 2),
        },
        "battery": battery_status,
    }
