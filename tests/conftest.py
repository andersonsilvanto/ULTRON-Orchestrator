from collections.abc import Iterator

import pytest

from app import secrets_manager


class _IsolatedKeyring:
    def __init__(self) -> None:
        self.credentials: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, account: str) -> str | None:
        return self.credentials.get((service, account))

    def set_password(self, service: str, account: str, value: str) -> None:
        self.credentials[(service, account)] = value


@pytest.fixture(autouse=True)
def isolate_os_keyring(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    backend = _IsolatedKeyring()
    monkeypatch.setattr(secrets_manager, "_get_backend", lambda: backend)
    yield
