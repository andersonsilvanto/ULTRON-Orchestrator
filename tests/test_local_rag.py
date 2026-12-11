from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from app import main
from app.models_config import AliasConfig, ModelsConfig, ProviderConfig, RagConfig
from rag.local_rag import (
    LocalRAG,
    OllamaEmbeddingError,
    discover_source_files,
    iter_text_chunks,
)


def _config() -> ModelsConfig:
    return ModelsConfig(
        aliases={
            "local": AliasConfig(min_tier="T3", candidates=["ollama"]),
        },
        providers={
            "ollama": ProviderConfig(
                provider="ollama",
                model="llama3.1:8b",
                base_url="http://127.0.0.1:11434",
                tier="T3",
                data_classes=["public", "internal", "private"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
        rag=RagConfig(enabled=True),
    )


def _mock_embedding_request(monkeypatch: pytest.MonkeyPatch) -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"embedding": [0.25, 0.75]}
    request = Mock(return_value=response)
    monkeypatch.setattr("rag.local_rag.requests.post", request)
    return request


def test_embedding_posts_model_and_prompt_to_local_ollama(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    post = _mock_embedding_request(monkeypatch)
    rag = LocalRAG(
        database_path=tmp_path / "vectors",
        embedding_model="nomic-embed-text",
    )

    assert rag.embed("project question") == [0.25, 0.75]
    post.assert_called_once_with(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": "project question"},
        timeout=15.0,
    )


def test_embedding_reports_ollama_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    post = Mock(side_effect=requests.ConnectionError("offline"))
    monkeypatch.setattr("rag.local_rag.requests.post", post)
    rag = LocalRAG(database_path=tmp_path / "vectors")

    with pytest.raises(OllamaEmbeddingError, match="Ollama is offline"):
        rag.embed("project question")


def test_chunks_have_character_overlap_and_line_metadata() -> None:
    content = "0123456789\n" * 100

    chunks = iter_text_chunks(content)

    assert len(chunks) == 2
    assert chunks[0][2][-150:] == chunks[1][2][:150]
    assert chunks[0][3:] == (1, 73)
    assert chunks[1][3:] == (60, 101)


def test_index_is_incremental_and_search_returns_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    post = _mock_embedding_request(monkeypatch)
    project = tmp_path / "sample-project"
    source = project / "src" / "main.py"
    source.parent.mkdir(parents=True)
    source.write_text("first line\n" * 130, encoding="utf-8")
    (project / ".git").mkdir()
    (project / ".git" / "ignored.py").write_text("ignored", encoding="utf-8")
    (project / "node_modules").mkdir()
    (project / "node_modules" / "ignored.js").write_text("ignored", encoding="utf-8")
    rag = LocalRAG(database_path=tmp_path / "vectors")

    indexed = rag.index_directory(project)

    assert indexed["indexed_files"] == 1
    assert indexed["indexed_chunks"] == 3
    assert indexed["total_chunks"] == 3
    assert rag.total_chunks() == 3
    assert len(discover_source_files(project)) == 1

    post.reset_mock()
    unchanged = rag.index_directory(project)
    assert unchanged == {"indexed_files": 0, "indexed_chunks": 0, "total_chunks": 3}
    post.assert_not_called()

    results = rag.search("first line", top_k=1)
    assert len(results) == 1
    assert results[0]["source_path"] == "src/main.py"
    assert results[0]["chunk_index"] in {0, 1, 2}
    assert "first line" in results[0]["content"]

    source.write_text("updated line\n" * 90, encoding="utf-8")
    updated = rag.index_directory(project)
    assert updated == {"indexed_files": 1, "indexed_chunks": 2, "total_chunks": 2}
    updated_results = rag.search("updated line", top_k=4)
    assert len(updated_results) == 2
    assert all("updated line" in result["content"] for result in updated_results)

    source.unlink()
    removed = rag.index_directory(project)
    assert removed["total_chunks"] == 0
    assert rag.search("first line") == []


def test_index_rejects_non_directory(tmp_path: Path) -> None:
    rag = LocalRAG(database_path=tmp_path / "vectors")

    with pytest.raises(ValueError, match="not a directory"):
        rag.index_directory(tmp_path / "missing")


def test_rag_endpoints_index_and_report_chunk_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "local-rag-test-key")
    monkeypatch.setattr(main, "is_same_origin_loopback_request", lambda _request: True)
    old_overrides = main.app.dependency_overrides.copy()
    main.app.dependency_overrides[main.load_models_config] = _config

    indexed_paths: list[Path] = []

    class FakeLocalRAG:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def index_directory(self, path: Path) -> dict[str, int]:
            indexed_paths.append(path)
            return {"indexed_files": 2, "indexed_chunks": 3, "total_chunks": 3}

        def total_chunks(self) -> int:
            return 3

    monkeypatch.setattr(main, "LocalRAG", FakeLocalRAG)
    client = TestClient(main.app)
    try:
        indexed = client.post(
            "/rag/index",
            headers={"Authorization": "Bearer local-rag-test-key"},
            json={"path": str(tmp_path)},
        )
        status = client.get(
            "/rag/status",
            headers={"Authorization": "Bearer local-rag-test-key"},
        )
    finally:
        main.app.dependency_overrides.clear()
        main.app.dependency_overrides.update(old_overrides)

    assert indexed.status_code == 200
    assert indexed.json() == {
        "indexed_files": 2,
        "indexed_chunks": 3,
        "total_chunks": 3,
    }
    assert indexed_paths == [tmp_path]
    assert status.status_code == 200
    assert status.json() == {"total_chunks": 3}
