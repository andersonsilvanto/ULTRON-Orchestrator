import logging
import socket
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable

import uvicorn

from app.paths import ensure_models_config_file, user_data_path

logger = logging.getLogger(__name__)


def _find_available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _wait_until_ready(
    url: str,
    server_thread: threading.Thread,
    *,
    timeout: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not server_thread.is_alive():
            raise RuntimeError("The ULTRON local server stopped during startup.")
        try:
            with urllib.request.urlopen(f"{url}/ui", timeout=0.5):
                return
        except (OSError, urllib.error.URLError):
            sleep(0.2)
    raise TimeoutError("The ULTRON local server did not become ready in time.")


def _show_error(message: str) -> None:
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(  # type: ignore[attr-defined]
            None,
            message,
            "ULTRON-Orchestrator",
            0x10,
        )
    except (AttributeError, OSError):
        logger.error(message)


def main() -> None:
    log_path = user_data_path("logs", "desktop.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        ensure_models_config_file()
        from app.main import app

        port = _find_available_port()
        base_url = f"http://127.0.0.1:{port}"
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                log_config=None,
                log_level="warning",
                access_log=False,
            )
        )
        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()
        _wait_until_ready(base_url, server_thread)
        webbrowser.open(f"{base_url}/ui", new=1)
        while server_thread.is_alive():
            server_thread.join(timeout=1.0)
    except Exception as exc:
        logger.exception("ULTRON desktop startup failed.")
        _show_error(f"Não foi possível iniciar o ULTRON-Orchestrator: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
