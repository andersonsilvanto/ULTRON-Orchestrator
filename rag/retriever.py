from typing import Any

import chromadb

from rag.embeddings import OllamaEmbeddingFunction
from rag.indexer import COLLECTION_NAME, VECTOR_STORE_PATH
from tools.registry import register_tool


@register_tool
def search_local_knowledge(
    query: str,
    top_k: int = 4,
) -> list[dict[str, str]]:
    """Search indexed local project files and return matching text with its relative source path."""
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("The search query must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    embedding_function = OllamaEmbeddingFunction()
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_PATH))
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )
    result_count = collection.count()
    if result_count == 0:
        return []

    query_embedding = embedding_function([normalized_query])[0]
    matches: dict[str, Any] = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, result_count),
        include=["documents", "metadatas"],
    )
    documents = matches.get("documents")
    metadatas = matches.get("metadatas")
    if not documents or not documents[0]:
        return []
    if not metadatas or metadatas[0] is None:
        raise RuntimeError("The local knowledge results are missing source metadata.")

    results: list[dict[str, str]] = []
    for text, metadata in zip(documents[0], metadatas[0], strict=True):
        source_path = metadata.get("source_path") if metadata else None
        if not isinstance(text, str) or not isinstance(source_path, str):
            raise TypeError("A local knowledge result has invalid source metadata.")
        results.append({"text": text, "source_path": source_path})
    return results
