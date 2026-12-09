import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models_config import DataClass
from app.paths import user_data_root

TelemetryErrorCode = Literal[
    "provider_unavailable",
    "invalid_provider_response",
    "stream_interrupted",
]

_TABLE_NAME = "telemetry_events"
PROJECT_ROOT = user_data_root()
_EXPECTED_COLUMNS = (
    "id",
    "timestamp",
    "provider",
    "model",
    "alias",
    "data_class",
    "task_type",
    "latency_ms",
    "status",
    "attempts",
    "error_code",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)


class TelemetryStoreError(RuntimeError):
    pass


class TelemetryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: datetime
    provider: str = Field(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$")
    model: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")
    alias: str = Field(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$")
    data_class: DataClass
    task_type: Literal["chat.completion"] = "chat.completion"


class TelemetryResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    latency_ms: int = Field(ge=0)
    status: Literal["success", "error"]
    attempts: int = Field(ge=1)
    error_code: TelemetryErrorCode | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_error_code(self) -> "TelemetryResult":
        if (self.status == "success") != (self.error_code is None):
            raise ValueError("Telemetry status and error code do not match.")
        return self


class DashboardTelemetryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: datetime
    provider: str
    model: str
    alias: str
    data_class: DataClass
    latency_ms: int | None = Field(default=None, ge=0)
    status: Literal["success", "error"]


class TelemetryStore:
    def __init__(self, database_path: Path, allowed_root: Path) -> None:
        root = allowed_root.resolve()
        path = Path(database_path)
        if not path.is_absolute():
            raise TelemetryStoreError("Telemetry database path must be absolute.")

        try:
            resolved_path = path.resolve()
            resolved_path.relative_to(root)
        except (OSError, ValueError) as exc:
            raise TelemetryStoreError(
                "Telemetry database must be stored under the local project root."
            ) from exc

        if resolved_path.suffix.lower() != ".sqlite3":
            raise TelemetryStoreError("Telemetry database must use a .sqlite3 file.")

        self.allowed_root = root
        self.database_path = resolved_path

    def start_event(
        self,
        *,
        provider: str,
        model: str,
        alias: str,
        data_class: DataClass,
    ) -> int:
        event = TelemetryEvent(
            timestamp=datetime.now(UTC),
            provider=provider,
            model=model,
            alias=alias,
            data_class=data_class,
        )
        with self._database() as connection:
            cursor = connection.execute(
                """
                INSERT INTO telemetry_events (
                    timestamp, provider, model, alias, data_class, task_type,
                    status, attempts
                ) VALUES (?, ?, ?, ?, ?, ?, 'in_progress', 1)
                """,
                (
                    event.timestamp.isoformat(),
                    event.provider,
                    event.model,
                    event.alias,
                    event.data_class,
                    event.task_type,
                ),
            )
            if cursor.lastrowid is None:
                raise TelemetryStoreError("Telemetry event could not be created.")
            return cursor.lastrowid

    def finish_event(
        self,
        event_id: int,
        result: TelemetryResult,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        with self._database() as connection:
            cursor = connection.execute(
                """
                UPDATE telemetry_events
                SET provider = COALESCE(?, provider),
                    model = COALESCE(?, model),
                    latency_ms = ?, status = ?, attempts = ?, error_code = ?,
                    prompt_tokens = ?, completion_tokens = ?, total_tokens = ?
                WHERE id = ? AND status = 'in_progress'
                """,
                (
                    provider,
                    model,
                    result.latency_ms,
                    result.status,
                    result.attempts,
                    result.error_code,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.total_tokens,
                    event_id,
                ),
            )
            if cursor.rowcount != 1:
                raise TelemetryStoreError("Telemetry event could not be finalized.")

    def purge_expired_telemetry(self, retention_days: int) -> int:
        if type(retention_days) is not int or retention_days <= 0:
            raise ValueError("retention_days must be a positive integer.")

        cutoff = datetime.now(UTC) - timedelta(days=retention_days)
        with self._database() as connection:
            cursor = connection.execute(
                "DELETE FROM telemetry_events WHERE timestamp < ?",
                (cutoff.isoformat(),),
            )
            return cursor.rowcount

    def list_recent_events(
        self,
        limit: int = 20,
    ) -> list[DashboardTelemetryEvent]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100.")

        with self._database() as connection:
            rows = connection.execute(
                """
                SELECT timestamp, provider, model, alias, data_class,
                       latency_ms, status
                FROM telemetry_events
                WHERE status IN ('success', 'error')
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            DashboardTelemetryEvent(
                timestamp=row[0],
                provider=row[1],
                model=row[2],
                alias=row[3],
                data_class=row[4],
                latency_ms=row[5],
                status=row[6],
            )
            for row in rows
        ]

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        connection: sqlite3.Connection | None = None
        try:
            resolved_path = self.database_path.resolve()
            resolved_path.relative_to(self.allowed_root)
            if resolved_path != self.database_path:
                raise TelemetryStoreError(
                    "Telemetry database must not be redirected through a symlink."
                )
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.database_path), timeout=5.0)
            with connection:
                self._ensure_schema(connection)
                yield connection
        except TelemetryStoreError:
            raise
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            raise TelemetryStoreError(
                "Operational telemetry storage is unavailable."
            ) from exc
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry_events (
                id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                alias TEXT NOT NULL,
                data_class TEXT NOT NULL
                    CHECK (data_class IN ('public', 'internal', 'private')),
                task_type TEXT NOT NULL CHECK (task_type = 'chat.completion'),
                latency_ms INTEGER CHECK (latency_ms IS NULL OR latency_ms >= 0),
                status TEXT NOT NULL
                    CHECK (status IN ('in_progress', 'success', 'error')),
                attempts INTEGER NOT NULL CHECK (attempts > 0),
                error_code TEXT CHECK (
                    error_code IS NULL OR error_code IN (
                        'provider_unavailable',
                        'invalid_provider_response',
                        'stream_interrupted'
                    )
                ),
                prompt_tokens INTEGER CHECK (
                    prompt_tokens IS NULL OR prompt_tokens >= 0
                ),
                completion_tokens INTEGER CHECK (
                    completion_tokens IS NULL OR completion_tokens >= 0
                ),
                total_tokens INTEGER CHECK (
                    total_tokens IS NULL OR total_tokens >= 0
                )
            )
            """
        )
        columns = tuple(
            row[1]
            for row in connection.execute(
                f"PRAGMA table_xinfo({_TABLE_NAME})"
            ).fetchall()
        )
        if columns != _EXPECTED_COLUMNS:
            raise TelemetryStoreError("Telemetry database schema is not trusted.")

        objects = connection.execute(
            """
            SELECT type, name
            FROM sqlite_master
            WHERE name NOT LIKE 'sqlite_%'
            """,
        ).fetchall()
        if [(row[0], row[1]) for row in objects] != [("table", _TABLE_NAME)]:
            raise TelemetryStoreError("Telemetry database schema is not trusted.")


def purge_expired_telemetry(retention_days: int) -> int:
    store = TelemetryStore(
        PROJECT_ROOT / "data" / "telemetry.sqlite3",
        allowed_root=PROJECT_ROOT,
    )
    return store.purge_expired_telemetry(retention_days)
