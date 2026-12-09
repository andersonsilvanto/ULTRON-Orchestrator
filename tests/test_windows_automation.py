from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from tools import windows_automation
from tools.registry import execute_tool, get_tool_schemas

AUTH_TOKEN = "windows-automation-test-key"


def test_automation_tools_are_registered_for_function_calling() -> None:
    names = {item["function"]["name"] for item in get_tool_schemas()}

    assert {"open_app", "search_youtube", "get_system_telemetry"} <= names


def test_open_app_uses_only_configured_alias_without_a_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popen = Mock()
    monkeypatch.setattr(windows_automation.subprocess, "Popen", popen)

    result = execute_tool("open_app", {"app_alias": "vscode"})
    blocked = execute_tool("open_app", {"app_alias": "powershell"})

    assert result == {
        "status": "success",
        "output": {"app_alias": "vscode", "started": True},
        "error": None,
    }
    assert blocked["status"] == "error"
    popen.assert_called_once()
    assert popen.call_args.args[0] == ["code"]
    assert popen.call_args.kwargs["shell"] is False


def test_youtube_search_url_is_encoded_and_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(windows_automation.webbrowser, "open", open_browser)

    result = execute_tool("search_youtube", {"query": "lofi & focus"})

    assert windows_automation.build_youtube_search_url("lofi & focus") == (
        "https://www.youtube.com/results?search_query=lofi+%26+focus"
    )
    assert result == {"status": "success", "output": {"opened": True}, "error": None}
    open_browser.assert_called_once_with(
        "https://www.youtube.com/results?search_query=lofi+%26+focus"
    )


def test_system_telemetry_returns_cpu_memory_disk_and_battery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gib = 1024**3
    monkeypatch.setattr(
        windows_automation.psutil,
        "cpu_percent",
        Mock(return_value=12.345),
    )
    monkeypatch.setattr(
        windows_automation.psutil,
        "virtual_memory",
        Mock(return_value=SimpleNamespace(used=4 * gib, total=16 * gib, percent=25)),
    )
    monkeypatch.setattr(
        windows_automation.psutil,
        "disk_usage",
        Mock(
            return_value=SimpleNamespace(
                used=100 * gib,
                total=250 * gib,
                free=150 * gib,
                percent=40,
            )
        ),
    )
    monkeypatch.setattr(
        windows_automation.psutil,
        "sensors_battery",
        Mock(return_value=SimpleNamespace(percent=73.2, power_plugged=True)),
    )

    result = execute_tool("get_system_telemetry", {})

    assert result["status"] == "success"
    assert result["output"] == {
        "cpu": {"percent": 12.35},
        "memory": {"used_gb": 4.0, "total_gb": 16.0, "percent": 25},
        "disk": {
            "used_gb": 100.0,
            "total_gb": 250.0,
            "free_gb": 150.0,
            "percent": 40,
        },
        "battery": {"available": True, "percent": 73.2, "plugged": True},
    }


def test_system_telemetry_endpoint_requires_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", AUTH_TOKEN)
    monkeypatch.setattr(
        main,
        "get_system_telemetry",
        lambda: {
            "cpu": {"percent": 5.0},
            "memory": {"percent": 20.0, "used_gb": 2.0, "total_gb": 8.0},
            "disk": {
                "percent": 30.0,
                "used_gb": 30.0,
                "total_gb": 100.0,
                "free_gb": 70.0,
            },
            "battery": {"available": False, "percent": None, "plugged": None},
        },
    )
    client = TestClient(main.app)

    unauthorized = client.get("/system/telemetry")
    response = client.get(
        "/system/telemetry",
        headers={"Authorization": f"Bearer {AUTH_TOKEN}"},
    )

    assert unauthorized.status_code == 401
    assert response.status_code == 200
    assert response.json()["battery"]["available"] is False
