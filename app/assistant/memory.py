import json
import os
import re
import sqlite3
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from app.assistant.contracts import MemoryFact, PendingAction, SessionMessage
from app.models_config import DataClass

DEFAULT_ASSISTANT_MEMORY_WINDOW = 12
DEFAULT_ASSISTANT_MEMORY_RETENTION_DAYS = 30
_MESSAGE_TABLE = "assistant_messages"
_ACTION_TABLE = "assistant_pending_actions"
_EXPECTED_TABLES = {_MESSAGE_TABLE, _ACTION_TABLE}
_SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|
    password|passwd|secret|credential)\b
    \s*[:=]\s*["']?[^\s,;'"<>]+
    """
)
_BEARER_SECRET = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+=*")
_TOKEN_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|"
    r"github_pat_[A-Za-z0-9_]{12,}|AKIA[A-Z0-9]{16})\b"
)


class AssistantMemoryError(RuntimeError):
    pass


class PendingActionConflictError(AssistantMemoryError):
    pass


def _positive_setting(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def sanitize_sensitive_text(value: str) -> str:
    sanitized = _SECRET_ASSIGNMENT.sub("[REDACTED]", value)
    sanitized = _BEARER_SECRET.sub("Bearer [REDACTED]", sanitized)
    return _TOKEN_SECRET.sub("[REDACTED]", sanitized)


def sanitize_memory_fact(fact: MemoryFact) -> MemoryFact:
    return MemoryFact.model_validate(
        {
            **fact.model_dump(),
            "key": sanitize_sensitive_text(fact.key),
            "value": sanitize_sensitive_text(fact.value),
        }
    )


def sanitize_sensitive_data(value: object) -> object:
    if isinstance(value, str):
        return sanitize_sensitive_text(value)
    if isinstance(value, list):
        return [sanitize_sensitive_data(item) for item in value]
    if isinstance(value, dict):
        return {
            sanitize_sensitive_text(str(key)): sanitize_sensitive_data(item)
            for key, item in value.items()
        }
    return value


class AssistantMemoryStore:
    def __init__(
        self,
        database_path: Path | None = None,
        *,
        allowed_root: Path | None = None,
        window_size: int | None = None,
        retention_days: int | None = None,
    ) -> None:
        root = (allowed_root or Path(__file__).resolve().parents[2]).resolve()
        path = database_path or root / "data" / "assistant_memory.sqlite3"
        if not path.is_absolute():
            raise AssistantMemoryError("Assistant memory database path must be absolute.")
        if path.is_symlink():
            raise AssistantMemoryError(
                "Assistant memory database must not be a symlink."
            )
        try:
            resolved_path = path.resolve()
            resolved_path.relative_to(root)
        except (OSError, ValueError) as exc:
            raise AssistantMemoryError(
                "Assistant memory database must stay under the project root."
            ) from exc
        if resolved_path.suffix.lower() != ".sqlite3":
            raise AssistantMemoryError(
                "Assistant memory database must use a .sqlite3 file."
            )

        self.allowed_root = root
        self.database_path = resolved_path
        self.window_size = (
            _positive_setting(
                "ASSISTANT_MEMORY_WINDOW_MESSAGES",
                DEFAULT_ASSISTANT_MEMORY_WINDOW,
            )
            if window_size is None
            else _require_positive(window_size, "window_size")
        )
        self.retention_days = (
            _positive_setting(
                "ASSISTANT_MEMORY_RETENTION_DAYS",
                DEFAULT_ASSISTANT_MEMORY_RETENTION_DAYS,
            )
            if retention_days is None
            else _require_positive(retention_days, "retention_days")
        )

    def add_message(self, message: SessionMessage) -> SessionMessage:
        safe_message = message.model_copy(
            update={"content": sanitize_sensitive_text(message.content)}
        )
        with self._database() as connection:
            connection.execute(
                """
                INSERT INTO assistant_messages (
                    session_id, role, content, data_class, timestamp, provider_used,
                    tool_call_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    safe_message.session_id,
                    safe_message.role,
                    safe_message.content,
                    safe_message.data_class,
                    safe_message.timestamp.astimezone(UTC).isoformat(),
                    safe_message.provider_used,
                    safe_message.tool_call_id,
                ),
            )
        return safe_message

    def list_recent_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[SessionMessage]:
        count = self.window_size if limit is None else _require_positive(limit, "limit")
        with self._database() as connection:
            rows = connection.execute(
                """
                SELECT session_id, role, content, data_class, timestamp, provider_used,
                    tool_call_id
                FROM assistant_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, count),
            ).fetchall()
        rows.reverse()
        try:
            return [
                SessionMessage(
                    session_id=row[0],
                    role=row[1],
                    content=sanitize_sensitive_text(row[2]),
                    data_class=row[3],
                    timestamp=row[4],
                    provider_used=row[5],
                    tool_call_id=row[6],
                )
                for row in rows
            ]
        except ValidationError as exc:
            raise AssistantMemoryError(
                "Stored assistant session data is invalid."
            ) from exc

    def session_contains_private(self, session_id: str) -> bool:
        with self._database() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM assistant_messages
                WHERE session_id = ? AND data_class = 'private'
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return row is not None

    def session_data_class(self, session_id: str) -> DataClass | None:
        with self._database() as connection:
            row = connection.execute(
                """
                SELECT data_class FROM assistant_messages
                WHERE session_id = ?
                ORDER BY CASE data_class
                    WHEN 'private' THEN 3
                    WHEN 'internal' THEN 2
                    ELSE 1
                END DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return row[0] if row is not None else None

    def purge_expired(self, retention_days: int | None = None) -> int:
        retention = (
            self.retention_days
            if retention_days is None
            else _require_positive(retention_days, "retention_days")
        )
        cutoff = (datetime.now(UTC) - timedelta(days=retention)).isoformat()
        with self._database() as connection:
            message_cursor = connection.execute(
                "DELETE FROM assistant_messages WHERE timestamp < ?",
                (cutoff,),
            )
            action_cursor = connection.execute(
                "DELETE FROM assistant_pending_actions WHERE created_at < ?",
                (cutoff,),
            )
        return message_cursor.rowcount + action_cursor.rowcount

    def create_pending_action(self, action: PendingAction) -> PendingAction:
        if action.status != "AGUARDANDO_APROVACAO_HUMANA":
            raise ValueError("A new assistant action must await human approval.")
        safe_arguments = sanitize_sensitive_data(action.arguments)
        safe_action = PendingAction.model_validate(
            {
                **action.model_dump(exclude={"arguments"}),
                "arguments": safe_arguments,
            }
        )
        try:
            arguments_json = json.dumps(
                safe_action.arguments,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as exc:
            raise AssistantMemoryError(
                "Pending action arguments are not valid JSON."
            ) from exc
        with self._database() as connection:
            connection.execute(
                """
                INSERT INTO assistant_pending_actions (
                    action_id, tool_name, description, arguments_json, status,
                    created_at, claimed
                ) VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    safe_action.action_id,
                    safe_action.tool_name,
                    sanitize_sensitive_text(safe_action.description),
                    arguments_json,
                    safe_action.status,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return safe_action

    def get_pending_action(self, action_id: str) -> PendingAction:
        with self._database() as connection:
            row = connection.execute(
                """
                SELECT action_id, tool_name, description, arguments_json, status
                FROM assistant_pending_actions
                WHERE action_id = ?
                """,
                (action_id,),
            ).fetchone()
        if row is None:
            raise PendingActionConflictError("Assistant action was not found.")
        return self._action_from_row(row)

    def claim_pending_action(self, action_id: str) -> PendingAction:
        with self._database() as connection:
            cursor = connection.execute(
                """
                UPDATE assistant_pending_actions SET claimed = 1
                WHERE action_id = ?
                  AND status = 'AGUARDANDO_APROVACAO_HUMANA'
                  AND claimed = 0
                """,
                (action_id,),
            )
            if cursor.rowcount != 1:
                raise PendingActionConflictError(
                    "Assistant action is missing, already claimed, or already decided."
                )
            row = connection.execute(
                """
                SELECT action_id, tool_name, description, arguments_json, status
                FROM assistant_pending_actions
                WHERE action_id = ?
                """,
                (action_id,),
            ).fetchone()
        if row is None:
            raise PendingActionConflictError("Assistant action was not found.")
        return self._action_from_row(row)

    def reject_pending_action(self, action_id: str) -> PendingAction:
        with self._database() as connection:
            cursor = connection.execute(
                """
                UPDATE assistant_pending_actions
                SET status = 'REJEITADA'
                WHERE action_id = ?
                  AND status = 'AGUARDANDO_APROVACAO_HUMANA'
                  AND claimed = 0
                """,
                (action_id,),
            )
            if cursor.rowcount != 1:
                raise PendingActionConflictError(
                    "Assistant action is missing, claimed, or already decided."
                )
        return self.get_pending_action(action_id)

    def complete_pending_action(self, action_id: str) -> PendingAction:
        with self._database() as connection:
            cursor = connection.execute(
                """
                UPDATE assistant_pending_actions
                SET status = 'EXECUTADA', claimed = 0
                WHERE action_id = ?
                  AND status = 'AGUARDANDO_APROVACAO_HUMANA'
                  AND claimed = 1
                """,
                (action_id,),
            )
            if cursor.rowcount != 1:
                raise PendingActionConflictError(
                    "Assistant action could not be finalized."
                )
        return self.get_pending_action(action_id)

    def release_pending_action(self, action_id: str) -> None:
        with self._database() as connection:
            cursor = connection.execute(
                """
                UPDATE assistant_pending_actions SET claimed = 0
                WHERE action_id = ?
                  AND status = 'AGUARDANDO_APROVACAO_HUMANA'
                  AND claimed = 1
                """,
                (action_id,),
            )
            if cursor.rowcount != 1:
                raise PendingActionConflictError(
                    "Assistant action claim could not be released."
                )

    @staticmethod
    def _action_from_row(row: tuple[object, ...]) -> PendingAction:
        try:
            arguments = json.loads(str(row[3]))
            if not isinstance(arguments, dict):
                raise TypeError("Pending action arguments must be an object.")
            return PendingAction(
                action_id=str(row[0]),
                tool_name=str(row[1]),
                description=sanitize_sensitive_text(str(row[2])),
                arguments=sanitize_sensitive_data(arguments),
                status=str(row[4]),
            )
        except (json.JSONDecodeError, TypeError, ValueError, ValidationError) as exc:
            raise AssistantMemoryError("Stored assistant action is invalid.") from exc

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        connection: sqlite3.Connection | None = None
        try:
            resolved_path = self.database_path.resolve()
            resolved_path.relative_to(self.allowed_root)
            if resolved_path != self.database_path or self.database_path.is_symlink():
                raise AssistantMemoryError(
                    "Assistant memory database must not be redirected by a symlink."
                )
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.database_path), timeout=5.0)
            with connection:
                self._ensure_schema(connection)
                yield connection
        except AssistantMemoryError:
            raise
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            raise AssistantMemoryError(
                "Assistant session storage is unavailable."
            ) from exc
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        existing_tables = {
            str(row[0])
            for row in connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                """
            ).fetchall()
        }
        if existing_tables - _EXPECTED_TABLES:
            raise AssistantMemoryError(
                "Assistant memory database contains an unexpected schema."
            )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS assistant_messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
                content TEXT NOT NULL,
                data_class TEXT NOT NULL CHECK (data_class IN ('public', 'internal', 'private')),
                timestamp TEXT NOT NULL,
                provider_used TEXT,
                tool_call_id TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS assistant_pending_actions (
                action_id TEXT PRIMARY KEY,
                tool_name TEXT NOT NULL CHECK (tool_name IN ('save_memory_fact', 'create_pipeline_task')),
                description TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN (
                        'AGUARDANDO_APROVACAO_HUMANA',
                        'EXECUTADA',
                        'REJEITADA'
                    )
                ),
                created_at TEXT NOT NULL,
                claimed INTEGER NOT NULL DEFAULT 0 CHECK (claimed IN (0, 1))
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS assistant_messages_session_timestamp_idx
            ON assistant_messages(session_id, id)
            """
        )
        message_columns = {
            str(row[1])
            for row in connection.execute(
                "PRAGMA table_info(assistant_messages)"
            )
        }
        if "tool_call_id" not in message_columns:
            connection.execute(
                "ALTER TABLE assistant_messages ADD COLUMN tool_call_id TEXT"
            )
        expected_columns = {
            _MESSAGE_TABLE: {
                "id",
                "session_id",
                "role",
                "content",
                "data_class",
                "timestamp",
                "provider_used",
                "tool_call_id",
            },
            _ACTION_TABLE: {
                "action_id",
                "tool_name",
                "description",
                "arguments_json",
                "status",
                "created_at",
                "claimed",
            },
        }
        for table, expected in expected_columns.items():
            columns = {
                str(row[1])
                for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if columns != expected:
                raise AssistantMemoryError(
                    "Assistant memory database has an unrecognized table schema."
                )


class ApprovedFactsStore:
    def __init__(
        self,
        facts_path: Path | None = None,
        *,
        allowed_root: Path | None = None,
    ) -> None:
        root = (allowed_root or Path(__file__).resolve().parents[2]).resolve()
        path = facts_path or root / ".context" / "memory" / "facts.json"
        if not path.is_absolute():
            raise AssistantMemoryError("Memory facts path must be absolute.")
        self.allowed_root = root
        self.facts_path = path
        self._lock = threading.RLock()
        self._validate_path()

    def list_facts(self) -> list[MemoryFact]:
        with self._lock:
            self._validate_path()
            if not self.facts_path.exists():
                return []
            try:
                data = json.loads(self.facts_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise AssistantMemoryError(
                    "Long-term assistant memory could not be read."
                ) from exc
        if not isinstance(data, list):
            raise AssistantMemoryError(
                "Long-term assistant memory must contain a JSON list."
            )
        try:
            facts = [MemoryFact.model_validate(item) for item in data]
        except ValidationError as exc:
            raise AssistantMemoryError(
                "Long-term assistant memory contains invalid facts."
            ) from exc
        return [
            sanitize_memory_fact(fact)
            for fact in facts
            if fact.approved
        ]

    def save_fact(self, fact: MemoryFact) -> MemoryFact:
        if not fact.approved:
            raise ValueError("Only approved memory facts may be persisted.")
        safe_fact = sanitize_memory_fact(fact)
        with self._lock:
            facts = self.list_facts()
            updated = [item for item in facts if item.fact_id != safe_fact.fact_id]
            updated.append(safe_fact)
            self._write_facts(updated)
        return safe_fact

    def _write_facts(self, facts: list[MemoryFact]) -> None:
        self._validate_path()
        temporary_path: Path | None = None
        try:
            self.facts_path.parent.mkdir(parents=True, exist_ok=True)
            self._validate_path()
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.facts_path.parent,
                prefix=".facts-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(
                    [fact.model_dump(mode="json") for fact in facts],
                    temporary_file,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                temporary_file.write("\n")
            os.replace(temporary_path, self.facts_path)
        except OSError as exc:
            raise AssistantMemoryError(
                "Long-term assistant memory could not be written."
            ) from exc
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise AssistantMemoryError(
                        "A temporary assistant memory file could not be removed."
                    ) from exc

    def _validate_path(self) -> None:
        try:
            resolved_path = self.facts_path.resolve()
            resolved_path.relative_to(self.allowed_root)
            resolved_parent = self.facts_path.parent.resolve()
            resolved_parent.relative_to(self.allowed_root)
        except (OSError, ValueError) as exc:
            raise AssistantMemoryError(
                "Long-term assistant memory must stay under the project root."
            ) from exc
        if self.facts_path.is_symlink():
            raise AssistantMemoryError(
                "Long-term assistant memory must not be a symlink."
            )


def _require_positive(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value
