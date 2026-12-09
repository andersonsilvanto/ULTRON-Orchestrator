import os
import shutil
import sys
from pathlib import Path

APP_NAME = "ULTRON-Orchestrator"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resource_root() -> Path:
    if not is_frozen():
        return project_root()
    extraction_path = getattr(sys, "_MEIPASS", None)
    if not isinstance(extraction_path, str):
        raise TypeError("The frozen application resource path must be a string.")
    return Path(extraction_path)


def user_data_root() -> Path:
    if not is_frozen():
        return project_root()
    local_app_data = os.environ.get("LOCALAPPDATA")
    base_path = (
        Path(local_app_data)
        if local_app_data
        else Path.home() / "AppData" / "Local"
    )
    return base_path / APP_NAME


def resource_path(*parts: str) -> Path:
    return resource_root().joinpath(*parts)


def user_data_path(*parts: str) -> Path:
    root = user_data_root()
    path = root.joinpath(*parts)
    if parts:
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path.mkdir(parents=True, exist_ok=True)
    return path


def data_path(*parts: str) -> Path:
    return user_data_path("data", *parts)


def config_path(*parts: str) -> Path:
    return user_data_path("config", *parts)


def workspace_root() -> Path:
    if not is_frozen():
        return project_root()
    path = user_data_path("workspace")
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_models_config_file() -> Path:
    default_path = resource_path("config", "models.yaml")
    if not is_frozen():
        return default_path

    configured_path = config_path("models.yaml")
    if configured_path.is_file():
        return configured_path
    if not default_path.is_file():
        raise FileNotFoundError(
            f"The packaged default model configuration is missing: {default_path}"
        )

    try:
        with default_path.open("rb") as source, configured_path.open("xb") as target:
            shutil.copyfileobj(source, target)
    except FileExistsError:
        if not configured_path.is_file():
            raise
    return configured_path
