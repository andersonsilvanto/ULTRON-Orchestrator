import math
import os
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_REQUEST_TIMEOUT = 30.0


class EmbeddingServiceError(RuntimeError):
    """Raised when Ollama cannot produce valid local embeddings."""


def _validate_local_base_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("OLLAMA_BASE_URL must be a loopback HTTP(S) base URL.")

    hostname = parsed.hostname
    if hostname is None:
        raise ValueError("OLLAMA_BASE_URL must include a loopback hostname.")
    if hostname.casefold() != "localhost":
        try:
            if not ip_address(hostname).is_loopback:
                raise ValueError("OLLAMA_BASE_URL must point to a loopback address.")
        except ValueError as exc:
            raise ValueError(
                "OLLAMA_BASE_URL must point to a loopback address."
            ) from exc
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("OLLAMA_BASE_URL contains an invalid port.") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("OLLAMA_BASE_URL contains an invalid port.")
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")


class OllamaEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB embedding function that calls Ollama's local embeddings API."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str | None = None,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        if not model.strip():
            raise ValueError("The embedding model name must not be empty.")
        if timeout <= 0:
            raise ValueError("The embedding request timeout must be positive.")
        self.model = model.strip()
        self.base_url = _validate_local_base_url(
            base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        )
        self.timeout = timeout

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: list[list[float]] = []
        endpoint = f"{self.base_url}/api/embeddings"
        for document in input:
            try:
                response = requests.post(
                    endpoint,
                    json={"model": self.model, "prompt": document},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                payload: Any = response.json()
            except requests.ConnectionError as exc:
                raise EmbeddingServiceError(
                    "Ollama is unavailable at the configured loopback address; "
                    "start Ollama and verify the embedding model is installed."
                ) from exc
            except requests.Timeout as exc:
                raise EmbeddingServiceError(
                    "Ollama did not respond before the embedding request timed out."
                ) from exc
            except requests.HTTPError as exc:
                response = exc.response
                status_code = response.status_code if response is not None else "unknown"
                raise EmbeddingServiceError(
                    f"Ollama rejected the embedding request (HTTP {status_code}); "
                    "verify the embedding model is installed."
                ) from exc
            except requests.RequestException as exc:
                raise EmbeddingServiceError(
                    "The local Ollama embedding request failed."
                ) from exc
            except ValueError as exc:
                raise EmbeddingServiceError(
                    "Ollama returned an invalid JSON embedding response."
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
                raise EmbeddingServiceError(
                    "Ollama returned an invalid embedding vector."
                )
            embeddings.append([float(value) for value in vector])
        return embeddings

    @staticmethod
    def name() -> str:
        return "ollama_nomic_embed_text"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "OllamaEmbeddingFunction":
        return OllamaEmbeddingFunction(
            model=str(config["model"]),
            base_url=str(config["base_url"]),
            timeout=float(config["timeout"]),
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
        }
