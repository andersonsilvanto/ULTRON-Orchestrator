import argparse
import hashlib
import os
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.paths import data_path, resource_root
from rag.embeddings import EmbeddingServiceError, OllamaEmbeddingFunction

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
UPSERT_BATCH_SIZE = 64
COLLECTION_NAME = "ultron_documents"
IGNORED_DIRECTORIES = frozenset(
    {".git", ".venv", "venv", "__pycache__", "node_modules"}
)
SUPPORTED_EXTENSIONS = frozenset({".md", ".txt", ".py", ".yaml"})
PROJECT_ROOT = resource_root()
VECTOR_STORE_PATH = data_path("vector_store")


def split_into_chunks(
    content: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than size.")
    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(content), step):
        chunk = content[start : start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def discover_source_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"Index path is not a directory: {root}")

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


def _create_collection() -> Any:
    import chromadb

    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddingFunction(),
    )


def _chunk_id(source_path: str, chunk_index: int) -> str:
    identity = f"{source_path}\0{chunk_index}".encode()
    return hashlib.sha256(identity).hexdigest()


def index_path(path: Path, *, collection: Any | None = None) -> int:
    root = path.expanduser().resolve()
    files = discover_source_files(root)
    target_collection = collection or _create_collection()
    indexed_chunks = 0

    for file_path in files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise OSError(f"Could not read source file: {file_path}") from exc

        source_path = file_path.relative_to(root).as_posix()
        chunks = split_into_chunks(content)
        ids = [
            _chunk_id(source_path, chunk_index)
            for chunk_index in range(len(chunks))
        ]
        old_records = target_collection.get(
            where={"source_path": source_path},
            include=["metadatas"],
        )
        old_ids = set(old_records.get("ids", []))

        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch_chunks = chunks[start : start + UPSERT_BATCH_SIZE]
            batch_ids = ids[start : start + UPSERT_BATCH_SIZE]
            target_collection.upsert(
                ids=batch_ids,
                documents=batch_chunks,
                metadatas=[
                    {
                        "source_path": source_path,
                        "repo_name": root.name,
                        "chunk_index": start + offset,
                    }
                    for offset in range(len(batch_chunks))
                ],
            )
        stale_ids = old_ids - set(ids)
        if stale_ids:
            target_collection.delete(ids=sorted(stale_ids))
        indexed_chunks += len(chunks)
    return indexed_chunks


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index local Markdown, text, Python and YAML files in ChromaDB."
    )
    parser.add_argument(
        "--path",
        required=True,
        type=Path,
        help="Directory to scan recursively.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        count = index_path(args.path)
    except (EmbeddingServiceError, OSError, sqlite3.Error, ValueError) as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {count} chunks from {args.path.expanduser().resolve()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
