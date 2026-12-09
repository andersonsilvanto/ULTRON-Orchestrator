import os
import webbrowser
from pathlib import Path
from typing import Annotated

import psutil
from pydantic import Field

from tools.guardrails import GuardrailViolation, validate_web_domain
from tools.registry import register_tool
from tools.skills_config import load_skills_config

_BYTES_PER_GIB = 1024**3


@register_tool
def open_url(url: str) -> dict[str, bool]:
    """Open an HTTP(S) URL on a configured allowlisted domain in the default browser."""
    config = load_skills_config()
    if "open_url" not in config["allowed_actions"]:
        raise ValueError("The open_url action is not allowlisted.")
    validate_web_domain(url, allowed_domains=config["allowed_web_domains"])
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("The URL must use the HTTP or HTTPS scheme.")
    opened = webbrowser.open(url)
    if not opened:
        raise RuntimeError("The default browser could not open the URL.")
    return {"opened": True}


@register_tool
def get_system_metrics() -> dict[str, dict[str, float]]:
    """Read current CPU, RAM, and system-disk usage; this tool does not change system settings."""
    config = load_skills_config()
    if "get_system_metrics" not in config["allowed_actions"]:
        raise GuardrailViolation("The get_system_metrics action is not allowlisted.")
    memory = psutil.virtual_memory()
    disk_root = Path.home().anchor or os.path.abspath(os.sep)
    disk = psutil.disk_usage(disk_root)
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
    }


@register_tool
def set_system_volume(level: Annotated[int, Field(ge=0, le=100)]) -> dict[str, int]:
    """Set the Windows master output volume to an integer percentage from 0 to 100 without opening a window."""
    config = load_skills_config()
    if "set_system_volume" not in config["allowed_actions"]:
        raise GuardrailViolation("The set_system_volume action is not allowlisted.")
    if os.name != "nt":
        raise OSError("Changing the master volume is only supported on Windows.")

    from ctypes import POINTER, cast

    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    device = AudioUtilities.GetSpeakers()
    interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    endpoint_volume = cast(interface, POINTER(IAudioEndpointVolume))
    endpoint_volume.SetMasterVolumeLevelScalar(level / 100, None)
    return {"level": level}
