from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main, paths


def test_development_paths_keep_resources_and_writable_data_in_project(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(paths.sys, "frozen", False, raising=False)
    monkeypatch.setattr(paths, "project_root", lambda: tmp_path)

    assert paths.resource_path("app", "ui", "index.html") == (
        tmp_path / "app" / "ui" / "index.html"
    )
    assert paths.data_path("telemetry.sqlite3") == (
        tmp_path / "data" / "telemetry.sqlite3"
    )
    assert paths.workspace_root() == tmp_path


def test_frozen_paths_separate_bundle_resources_and_user_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "bundle"
    default_config = bundle / "config" / "models.yaml"
    default_config.parent.mkdir(parents=True)
    default_config.write_text("aliases: {}\nproviders: {}\n", encoding="utf-8")
    local_app_data = tmp_path / "LocalAppData"
    monkeypatch.setattr(paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(paths.sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    assert paths.resource_path("config", "models.yaml") == default_config
    assert paths.user_data_root() == local_app_data / paths.APP_NAME
    assert paths.data_path("assistant_memory.sqlite3") == (
        local_app_data / paths.APP_NAME / "data" / "assistant_memory.sqlite3"
    )
    log_path = paths.user_data_path("logs", "desktop.log")
    log_path.write_text("frozen-launch-log", encoding="utf-8")
    assert log_path.read_text(encoding="utf-8") == "frozen-launch-log"
    assert log_path.is_relative_to(local_app_data)
    assert not str(log_path).casefold().startswith(
        str(Path("C:/Program Files")).casefold()
    )
    assert paths.workspace_root() == local_app_data / paths.APP_NAME / "workspace"

    user_config = paths.ensure_models_config_file()
    assert user_config == (
        local_app_data / paths.APP_NAME / "config" / "models.yaml"
    )
    assert user_config.read_text(encoding="utf-8") == default_config.read_text(
        encoding="utf-8"
    )

    user_config.write_text("aliases: {rapido: {min_tier: T2}}\n", encoding="utf-8")
    assert paths.ensure_models_config_file() == user_config
    assert "rapido" in user_config.read_text(encoding="utf-8")
    assert default_config.read_text(encoding="utf-8") == (
        "aliases: {}\nproviders: {}\n"
    )


def test_frozen_models_config_requires_packaged_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(paths.sys, "_MEIPASS", str(tmp_path / "missing"), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    with pytest.raises(FileNotFoundError, match="packaged default"):
        paths.ensure_models_config_file()


@pytest.mark.parametrize("frozen", [False, True])
def test_ui_and_models_config_are_resolved_from_the_active_resource_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frozen: bool,
) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "config").mkdir(parents=True)
    (bundle / "app" / "ui").mkdir(parents=True)
    (bundle / "config" / "models.yaml").write_text(
        "aliases: {}\nproviders: {}\n",
        encoding="utf-8",
    )
    ui_file = bundle / "app" / "ui" / "index.html"
    ui_file.write_text("<html>packaged-dashboard</html>", encoding="utf-8")
    monkeypatch.setattr(paths.sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(paths.sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(paths, "project_root", lambda: bundle)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))

    response = TestClient(main.app).get("/ui")

    assert response.status_code == 200
    assert "packaged-dashboard" in response.text
    assert paths.ensure_models_config_file().is_file()
