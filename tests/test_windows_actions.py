import ctypes
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import windows_actions
from tools.registry import execute_tool, get_tool_schemas


def test_windows_tools_are_registered_with_actionable_descriptions() -> None:
    schemas = {
        schema["function"]["name"]: schema["function"]
        for schema in get_tool_schemas()
    }

    for name in ("open_url", "get_system_metrics", "set_system_volume"):
        assert name in schemas
        assert schemas[name]["description"]

    level_schema = schemas["set_system_volume"]["parameters"]["properties"]["level"]
    assert level_schema["minimum"] == 0
    assert level_schema["maximum"] == 100


def test_open_url_uses_domain_guardrail_before_opening_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(windows_actions.webbrowser, "open", open_browser)

    allowed = execute_tool("open_url", {"url": "https://github.com/"})
    blocked = execute_tool("open_url", {"url": "https://github.com.attacker.test"})

    assert allowed == {"status": "success", "output": {"opened": True}, "error": None}
    assert blocked["status"] == "error"
    assert open_browser.call_count == 1
    open_browser.assert_called_once_with("https://github.com/")


def test_get_system_metrics_returns_cpu_memory_and_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gib = 1024**3
    monkeypatch.setattr(windows_actions.psutil, "cpu_percent", Mock(return_value=12.345))
    monkeypatch.setattr(
        windows_actions.psutil,
        "virtual_memory",
        Mock(return_value=SimpleNamespace(used=4 * gib, total=16 * gib, percent=25)),
    )
    monkeypatch.setattr(
        windows_actions.psutil,
        "disk_usage",
        Mock(return_value=SimpleNamespace(used=100 * gib, total=250 * gib, free=150 * gib, percent=40)),
    )

    result = execute_tool("get_system_metrics", {})

    assert result == {
        "status": "success",
        "output": {
            "cpu": {"percent": 12.35},
            "memory": {"used_gb": 4.0, "total_gb": 16.0, "percent": 25},
            "disk": {
                "used_gb": 100.0,
                "total_gb": 250.0,
                "free_gb": 150.0,
                "percent": 40,
            },
        },
        "error": None,
    }


def test_set_system_volume_rejects_out_of_range_before_changing_volume() -> None:
    below_range = execute_tool("set_system_volume", {"level": -1})
    above_range = execute_tool("set_system_volume", {"level": 101})

    assert below_range["status"] == "error"
    assert above_range["status"] == "error"


def test_set_system_volume_is_unavailable_outside_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(windows_actions.os, "name", "posix")

    result = execute_tool("set_system_volume", {"level": 50})

    assert result["status"] == "error"
    assert "only supported on Windows" in result["error"]


def test_set_system_volume_calls_core_audio_with_percentage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = Mock()
    device = Mock()
    device.Activate.return_value = object()
    audio_utilities = SimpleNamespace(GetSpeakers=Mock(return_value=device))
    audio_endpoint_type = SimpleNamespace(_iid_="endpoint-id")
    pycaw_module = ModuleType("pycaw.pycaw")
    pycaw_module.AudioUtilities = audio_utilities
    pycaw_module.IAudioEndpointVolume = audio_endpoint_type
    comtypes_module = ModuleType("comtypes")
    comtypes_module.CLSCTX_ALL = 1
    pycaw_package = ModuleType("pycaw")
    pycaw_package.__path__ = []
    monkeypatch.setattr(windows_actions.os, "name", "nt")
    monkeypatch.setattr(ctypes, "POINTER", Mock(return_value=object))
    monkeypatch.setattr(ctypes, "cast", Mock(return_value=endpoint))
    monkeypatch.setitem(sys.modules, "comtypes", comtypes_module)
    monkeypatch.setitem(sys.modules, "pycaw", pycaw_package)
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", pycaw_module)

    result = execute_tool("set_system_volume", {"level": 73})

    assert result == {"status": "success", "output": {"level": 73}, "error": None}
    endpoint.SetMasterVolumeLevelScalar.assert_called_once_with(0.73, None)
