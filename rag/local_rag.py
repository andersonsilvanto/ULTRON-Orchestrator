import hashlib
import math
import os
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "vectordb"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
TABLE_NAME = "ultron_chunks"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
REQUEST_TIMEOUT = 15.0
IGNORED_DIRECTORIES = frozenset(
    {".git", ".venv", "venv", "node_modules", "build", "dist", "__pycache__"}
)
SUPPORTED_EXTENSIONS = frozenset({".py", ".kt", ".java", ".md", ".yaml", ".txt"})


class LocalRAGError(RuntimeError):
    """Raised when local RAG storage or indexing is unavailable."""


class OllamaEmbeddingError(LocalRAGError):
    """Raised when local Ollama embeddings cannot be generated."""


def _validate_ollama_base_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Ollama URL must be a loopback HTTP(S) base URL.")

    hostname = parsed.hostname
    if hostname is None:
        raise ValueError("Ollama URL must include a loopback hostname.")
    if hostname.casefold() != "localhost":
        try:
            if not ip_address(hostname).is_loopback:
                raise ValueError("Ollama URL must point to a loopback address.")
        except ValueError as exc:
            raise ValueError("Ollama URL must point to a loopback address.") from exc
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("Ollama URL contains an invalid port.") from exc
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")


def iter_text_chunks(
    content: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[tuple[int, int, str, int, int]]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    chunks: list[tuple[int, int, str, int, int]] = []
    step = chunk_size - overlap
    for start in range(0, len(content), step):
        end = min(start + chunk_size, len(content))
        text = content[start:end]
        if text.strip():
            chunks.append(
                (
                    start,
                    end,
                    text,
                    content.count("\n", 0, start) + 1,
                    content.count("\n", 0, end) + 1,
                )
            )
    return chunks


def discover_source_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"RAG index path is not a directory: {root}")

    discovered: list[Path] = []
    for current, directories, filenames in os.walk(root, topdown=True):
        current_path = Path(current)
        directories[:] = [
            name
            for name in directories
            if name.casefold() not in IGNORED_DIRECTORIES
            and not (current_path / name).is_symlink()
        ]
        for filename in filenames:
            file_path = current_path / filename
            if (
                file_path.suffix.casefold() in SUPPORTED_EXTENSIONS
                and not file_path.is_symlink()
            ):
                discovered.append(file_path)
    return sorted(discovered)


class LocalRAG:
    def __init__(
        self,
        *,
        database_path: Path = DEFAULT_DATABASE_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout: float = REQUEST_TIMEOUT,
    ) -> None:
        if not embedding_model.strip():
            raise ValueError("Embedding model name must not be empty.")
        if timeout <= 0:
            raise ValueError("Embedding timeout must be positive.")
        self.database_path = Path(database_path)
        self.embedding_model = embedding_model.strip()
        self.ollama_base_url = _validate_ollama_base_url(ollama_base_url)
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload: Any = response.json()
        except requests.ConnectionError as exc:
            raise OllamaEmbeddingError(
                "Ollama is offline; local RAG is unavailable for this request."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaEmbeddingError(
                "Ollama did not respond before the local embedding timeout."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaEmbeddingError("The Ollama embedding request failed.") from exc
        except ValueError as exc:
            raise OllamaEmbeddingError(
                "Ollama returned an invalid embedding response."
            ) from exc

        vector = payload.get("embedding") if isinstance(payload, dict) else None
        if (
            not isinstance(vector, list)
            or not vector
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            )
        ):
            raise OllamaEmbeddingError("Ollama returned an invalid embedding vector.")
        return [float(value) for value in vector]

    def _connect(self, *, create: bool = False) -> Any | None:
        if not create and not self.database_path.exists():
            return None
        try:
            import lancedb
        except ImportError as exc:
            raise LocalRAGError("LanceDB is not installed.") from exc
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        return lancedb.connect(str(self.database_path))

    def _table(self, database: Any | None) -> Any | None:
        if database is None or not database.table_exists([TABLE_NAME]):
            return None
        return database.open_table(TABLE_NAME)

    def total_chunks(self) -> int:
        table = self._table(self._connect())
        return table.count_rows() if table is not None else 0

    def search(self, query: str, *, top_k: int = 4) -> list[dict[str, Any]]:
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("RAG search query must not be empty.")
        if not 1 <= top_k <= 50:
            raise ValueError("RAG top_k must be between 1 and 50.")
        table = self._table(self._connect())
        if table is None or table.count_rows() == 0:
            return []

        matches = (
            table.search(self.embed(normalized_query))
            .limit(top_k)
            .select(["source_path", "chunk_index", "line_start", "line_end", "content"])
            .to_list()
        )
        return [
            {
                "source_path": row["source_path"],
                "chunk_index": row["chunk_index"],
                "line_start": row["line_start"],
                "line_end": row["line_end"],
                "content": row["content"],
            }
            for row in matches
        ]

    def index_directory(self, path: Path) -> dict[str, int]:
        root = path.expanduser().resolve()
        files = discover_source_files(root)
        database = self._connect(create=True)
        table = self._table(database)
        existing_rows = (
            table.to_arrow()
            .select(["root_path", "source_path", "file_hash"])
            .to_pylist()
            if table is not None
            else []
        )
        current_sources: set[str] = set()
        hashes_by_source: dict[str, set[str]] = {}
        root_path = str(root)
        for row in existing_rows:
            if row["root_path"] == root_path:
                hashes_by_source.setdefault(row["source_path"], set()).add(
                    row["file_hash"]
                )

        indexed_files = 0
        indexed_chunks = 0
        for file_path in files:
            source_path = file_path.relative_to(root).as_posix()
            current_sources.add(source_path)
            try:
                content = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise LocalRAGError(
                    f"Could not read source file for RAG indexing: {source_path}"
                ) from exc
            file_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            existing_hashes = hashes_by_source.get(source_path, set())
            if file_hash in existing_hashes:
                self._delete_old_versions(
                    table,
                    root_path,
                    source_path,
                    file_hash,
                )
                continue

            chunks = iter_text_chunks(content)
            records = [
                {
                    "id": hashlib.sha256(
                        f"{root_path}\0{source_path}\0{file_hash}\0{chunk_index}".encode()
                    ).hexdigest(),
                    "vector": self.embed(chunk),
                    "root_path": root_path,
                    "repo_name": root.name,
                    "source_path": source_path,
                    "chunk_index": chunk_index,
                    "line_start": line_start,
                    "line_end": line_end,
                    "content": chunk,
                    "file_hash": file_hash,
                }
                for chunk_index, (_, _, chunk, line_start, line_end) in enumerate(chunks)
            ]

            if records:
                if table is None:
                    table = database.create_table(TABLE_NAME, data=records)
                else:
                    table.add(records)
                indexed_chunks += len(records)
            if table is not None:
                if records:
                    self._delete_old_versions(
                        table,
                        root_path,
                        source_path,
                        file_hash,
                    )
                else:
                    self._delete_source(table, root_path, source_path)
            indexed_files += 1

        if table is not None:
            for source_path in hashes_by_source.keys() - current_sources:
                self._delete_source(table, root_path, source_path)

        return {
            "indexed_files": indexed_files,
            "indexed_chunks": indexed_chunks,
            "total_chunks": table.count_rows() if table is not None else 0,
        }

    @staticmethod
    def _delete_source(table: Any, root_path: str, source_path: str) -> None:
        table.delete(
            f"root_path = '{root_path.replace(chr(39), chr(39) * 2)}' "
            f"AND source_path = '{source_path.replace(chr(39), chr(39) * 2)}'"
        )

    @classmethod
    def _delete_old_versions(
        cls,
        table: Any | None,
        root_path: str,
        source_path: str,
        current_hash: str,
    ) -> None:
        if table is None:
            return
        table.delete(
            f"root_path = '{root_path.replace(chr(39), chr(39) * 2)}' "
            f"AND source_path = '{source_path.replace(chr(39), chr(39) * 2)}' "
            f"AND file_hash != '{current_hash}'"
        )


def search_local_documents(
    query: str,
    *,
    top_k: int = 4,
    database_path: Path = DEFAULT_DATABASE_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> list[dict[str, Any]]:
    rag = LocalRAG(
        database_path=database_path,
        embedding_model=embedding_model,
        ollama_base_url=ollama_base_url,
    )
    return rag.search(query, top_k=top_k)
