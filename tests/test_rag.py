from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import requests

from rag import indexer, retriever
from rag.embeddings import EmbeddingServiceError, OllamaEmbeddingFunction
from rag.indexer import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    discover_source_files,
    index_path,
    split_into_chunks,
)


def test_ollama_embedding_function_calls_local_api_for_each_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = Mock()
    post.return_value.raise_for_status.return_value = None
    post.return_value.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    monkeypatch.setattr("rag.embeddings.requests.post", post)
    embedding_function = OllamaEmbeddingFunction()

    vectors = embedding_function(["first document", "second document"])

    assert list(map(list, vectors)) == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert post.call_count == 2
    assert post.call_args_list[0].args[0] == (
        "http://127.0.0.1:11434/api/embeddings"
    )
    assert post.call_args_list[0].kwargs["json"] == {
        "model": "nomic-embed-text",
        "prompt": "first document",
    }


def test_ollama_embedding_function_reports_offline_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rag.embeddings.requests.post",
        Mock(side_effect=requests.ConnectionError("connection refused")),
    )

    with pytest.raises(EmbeddingServiceError, match="Ollama is unavailable"):
        OllamaEmbeddingFunction()(["document"])


def test_embedding_base_url_must_be_loopback() -> None:
    with pytest.raises(ValueError, match="loopback"):
        OllamaEmbeddingFunction(base_url="https://ollama.example.com")


def test_chunks_have_configured_size_and_overlap() -> None:
    content = "x" * (CHUNK_SIZE * 2)

    chunks = split_into_chunks(content)

    assert [len(chunk) for chunk in chunks] == [
        CHUNK_SIZE,
        CHUNK_SIZE,
        CHUNK_OVERLAP * 2,
    ]
    assert chunks[0][-CHUNK_OVERLAP:] == chunks[1][:CHUNK_OVERLAP]


def test_discovery_ignores_virtual_environments_and_unlisted_extensions(
    tmp_path: Path,
) -> None:
    for folder in (".git", ".venv", "venv", "__pycache__", "node_modules"):
        ignored = tmp_path / folder
        ignored.mkdir()
        (ignored / "ignored.md").write_text("ignore", encoding="utf-8")
    (tmp_path / "source.py").write_text("print('ok')", encoding="utf-8")
    (tmp_path / "settings.yaml").write_text("mode: local", encoding="utf-8")
    (tmp_path / "ignored.yml").write_text("mode: local", encoding="utf-8")

    files = discover_source_files(tmp_path)

    assert [file.relative_to(tmp_path).as_posix() for file in files] == [
        "settings.yaml",
        "source.py",
    ]


class _MemoryCollection:
    def __init__(self) -> None:
        self.records: dict[str, tuple[str, dict[str, Any]]] = {}

    def get(self, *, where: dict[str, str], include: list[str]) -> dict[str, list[str]]:
        del include
        return {
            "ids": [
                record_id
                for record_id, (_, metadata) in self.records.items()
                if metadata["source_path"] == where["source_path"]
            ]
        }

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self.records.update(
            {
                record_id: (document, metadata)
                for record_id, document, metadata in zip(
                    ids,
                    documents,
                    metadatas,
                    strict=True,
                )
            }
        )

    def delete(self, *, ids: list[str]) -> None:
        for record_id in ids:
            self.records.pop(record_id, None)


def test_indexer_upserts_chunks_with_required_metadata_and_prunes_stale_chunks(
    tmp_path: Path,
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    document = source / "guide.md"
    document.write_text("a" * 1700, encoding="utf-8")
    collection = _MemoryCollection()

    first_count = index_path(source, collection=collection)
    document.write_text("short content", encoding="utf-8")
    second_count = index_path(source, collection=collection)

    assert first_count == 3
    assert second_count == 1
    assert len(collection.records) == 1
    chunk, metadata = next(iter(collection.records.values()))
    assert chunk == "short content"
    assert metadata == {
        "source_path": "guide.md",
        "repo_name": "repo",
        "chunk_index": 0,
    }


def test_index_path_persists_vectors_in_chromadb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chromadb

    source = tmp_path / "repository"
    source.mkdir()
    (source / "notes.md").write_text("Local semantic index.", encoding="utf-8")
    vector_store = tmp_path / "vector_store"
    monkeypatch.setattr(indexer, "VECTOR_STORE_PATH", vector_store)
    post = Mock()
    post.return_value.raise_for_status.return_value = None
    post.return_value.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    monkeypatch.setattr("rag.embeddings.requests.post", post)

    assert index_path(source) == 1

    client = chromadb.PersistentClient(path=str(vector_store))
    collection = client.get_collection(
        name=indexer.COLLECTION_NAME,
        embedding_function=OllamaEmbeddingFunction(),
    )
    result = collection.get(
        where={"source_path": "notes.md"},
        include=["documents", "metadatas"],
    )
    assert result["documents"] == ["Local semantic index."]
    assert result["metadatas"] == [
        {
            "source_path": "notes.md",
            "repo_name": "repository",
            "chunk_index": 0,
        }
    ]


def test_search_local_knowledge_returns_text_and_source_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "repository"
    source.mkdir()
    (source / "architecture.md").write_text(
        "The application uses a local orchestration service.",
        encoding="utf-8",
    )
    (source / "settings.yaml").write_text(
        "provider: ollama",
        encoding="utf-8",
    )
    vector_store = tmp_path / "vector_store"
    monkeypatch.setattr(indexer, "VECTOR_STORE_PATH", vector_store)
    monkeypatch.setattr(retriever, "VECTOR_STORE_PATH", vector_store)
    post = Mock()
    post.return_value.raise_for_status.return_value = None
    post.return_value.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    monkeypatch.setattr("rag.embeddings.requests.post", post)

    assert index_path(source) == 2
    results = retriever.search_local_knowledge("local service", top_k=4)

    assert len(results) == 2
    assert {
        (result["source_path"], result["text"])
        for result in results
    } == {
        (
            "architecture.md",
            "The application uses a local orchestration service.",
        ),
        ("settings.yaml", "provider: ollama"),
    }


def test_search_local_knowledge_is_registered_and_validates_inputs() -> None:
    from tools.registry import get_tool_schemas

    schema = next(
        item
        for item in get_tool_schemas()
        if item["function"]["name"] == "search_local_knowledge"
    )
    assert schema["function"]["parameters"]["properties"]["top_k"]["default"] == 4
    with pytest.raises(ValueError, match="must not be empty"):
        retriever.search_local_knowledge(" ")
    with pytest.raises(ValueError, match="positive integer"):
        retriever.search_local_knowledge("project", top_k=0)


def test_vector_store_directory_is_ignored() -> None:
    gitignore = Path(__file__).resolve().parents[1] / ".gitignore"

    ignored_paths = gitignore.read_text(encoding="utf-8")

    assert "*.sqlite" in ignored_paths
    assert "data/vector_store/" in ignored_paths
