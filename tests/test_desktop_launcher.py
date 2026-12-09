import sys
from pathlib import Path
from types import SimpleNamespace

import launcher_desktop


def test_desktop_launcher_opens_native_window_and_stops_server(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, object]] = []
    error_messages: list[str] = []
    webview = SimpleNamespace(
        create_window=lambda *args, **kwargs: calls.append(
            ("create_window", (args, kwargs))
        ),
        start=lambda **kwargs: calls.append(("start", kwargs)),
    )
    threading_module = launcher_desktop.threading
    real_thread_class = threading_module.Thread
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(launcher_desktop, "_show_error", error_messages.append)
    monkeypatch.setattr(launcher_desktop, "ensure_models_config_file", lambda: None)
    monkeypatch.setattr(
        launcher_desktop,
        "user_data_path",
        lambda *parts: tmp_path / "logs" / "desktop.log",
    )
    monkeypatch.setattr(launcher_desktop.logging, "basicConfig", lambda **_kwargs: None)
    monkeypatch.setattr(launcher_desktop, "_find_available_port", lambda: 23456)
    monkeypatch.setattr(
        launcher_desktop,
        "_wait_until_ready",
        lambda _url, _thread: calls.append(("ready", True)),
    )
    monkeypatch.setattr(
        launcher_desktop.uvicorn,
        "Config",
        lambda *_args, **_kwargs: object(),
    )

    class FakeServer:
        should_exit = False

        def run(self) -> None:
            pass

    server = FakeServer()
    monkeypatch.setattr(launcher_desktop.uvicorn, "Server", lambda _config: server)

    class FakeThread:
        def __init__(self, target: object, daemon: bool) -> None:
            self.target = target
            self.daemon = daemon
            self.alive = False
            self.join_timeout: float | None = None

        def start(self) -> None:
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

        def join(self, timeout: float) -> None:
            self.join_timeout = timeout
            self.alive = False

    threads: list[FakeThread] = []

    def make_thread(*args, **kwargs) -> FakeThread:
        target = kwargs.get("target", args[0] if args else None)
        daemon = kwargs.get("daemon", args[1] if len(args) > 1 else False)
        thread = FakeThread(target=target, daemon=daemon)
        threads.append(thread)
        return thread

    monkeypatch.setattr(
        launcher_desktop,
        "threading",
        SimpleNamespace(Thread=make_thread),
    )

    launcher_desktop.main()

    thread = threads[0]
    assert calls == [
        ("ready", True),
        (
            "create_window",
            (
                ("ULTRON-Orchestrator",),
                {
                    "url": "http://127.0.0.1:23456/ui",
                    "width": 1280,
                    "height": 850,
                    "min_size": (960, 640),
                },
            ),
        ),
        ("start", {"debug": False}),
    ]
    assert server.should_exit is True
    assert thread.join_timeout == 10.0
    assert thread.target.__self__ is server
    assert thread.daemon is True
    assert error_messages == []
    assert threading_module.Thread is real_thread_class
    named_thread = make_thread(
        target=server.run,
        daemon=True,
        name="ULTRON test thread",
    )
    assert named_thread.target.__self__ is server
