"""Client calls to local Qdrant and Ollama services."""

import json
import os
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
EMBED_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3:1.7b"
VECTOR_SIZE = 1024
ALIAS = "regulations"
SearchMode = Literal["dense", "bm25", "hybrid"]


class BackendError(RuntimeError):
    def __init__(self, backend: str, message: str, status: int | None = None):
        super().__init__(f"{backend}: {message}")
        self.backend = backend
        self.status = status


def request_json(
    backend: str,
    method: str,
    url: str,
    body: dict | None = None,
    timeout: int = 30,
) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="replace")
        raise BackendError(backend, message, exc.code) from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise BackendError(backend, str(exc)) from exc


def qdrant(method: str, path: str, data: dict | None = None, timeout: int = 30) -> dict:
    return request_json("Qdrant", method, QDRANT_URL + path, data, timeout)


def ollama(method: str, path: str, data: dict | None = None, timeout: int = 30) -> dict:
    return request_json("Ollama", method, OLLAMA_URL + path, data, timeout)


def embed(texts: list[str]) -> list[list[float]]:
    result = ollama("POST", "/api/embed", {
        "model": EMBED_MODEL,
        "input": texts,
        "truncate": False,
        "options": {"num_ctx": 4096},
    }, timeout=180)
    vectors = result.get("embeddings", [])
    if len(vectors) != len(texts) or any(len(vector) != VECTOR_SIZE for vector in vectors):
        raise BackendError("Ollama", f"Ожидалось {len(texts)} векторов размерности {VECTOR_SIZE}")
    return vectors


def search(
    question: str,
    mode: SearchMode,
    limit: int,
    min_similarity: float | None = None,
) -> list[dict]:
    lexical = {"query": {"text": question}, "using": "lexical_text"}
    if mode != "bm25":
        query_text = "Instruct: Retrieve the relevant company policy passage that answers the question."
        vector, = embed([f"{query_text}\nQuery: {question}"])
        dense = {"query": vector, "using": "dense", "params": {"hnsw_ef": 64}}
        if mode == "dense":
            query = dense
        else:
            query = {
                "prefetch": [{**branch, "limit": 20} for branch in (dense, lexical)],
                "query": {"fusion": "rrf"},
            }
    else:
        query = lexical
    path = f"/collections/{ALIAS}/points/query"
    output = {
        **query,
        "limit": limit,
        "with_payload": {"exclude": ["lexical_text"]},
    }
    if mode == "hybrid" and min_similarity is not None:
        confidence = {**dense, "limit": 1, "score_threshold": min_similarity}
        matches, result = qdrant("POST", path + "/batch", {
            "searches": [confidence, output],
        })["result"]
        return result["points"] if matches["points"] else []
    result = qdrant("POST", path, output)
    return result["result"]["points"]
