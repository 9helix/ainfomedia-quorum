"""Embeddings: batched, cached per unit/lane, served by an OpenAI-compatible endpoint.

Inputs are cached in SQLite on ``sha256(stage|lane|model|dim|text)`` so re-runs and threshold
changes never re-pay for embeddings. Vectors are L2-normalised before returning.
"""

from __future__ import annotations

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np

from .config import RunSettings
from .store import Store

LANES = ("full", "title", "key")


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


class Embedder:
    def __init__(self, run: RunSettings, store: Store, http: httpx.Client | None = None):
        self.run = run
        self.model = run.embed_model
        self.dim = run.embedding.dimension
        self.settings = run.embedding
        self.store = store
        self._http = http or httpx.Client(timeout=self.settings.timeout_s)
        self._local = None
        self._lock = threading.Lock()
        self.remote_calls = 0

    def close(self) -> None:
        self._http.close()

    @property
    def cache_stage(self) -> str:
        return f"embedding:dim{self.dim}"

    def _cache_key(self, lane: str, text: str) -> str:
        return f"{self.cache_stage}:{lane}:{self.model}:{_text_hash(text)}"

    def _fetch_local(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._local is None:
                from sentence_transformers import SentenceTransformer

                self._local = SentenceTransformer(self.model)
        vectors = self._local.encode(
            texts, normalize_embeddings=True, batch_size=self.settings.batch_size
        )
        self.remote_calls += 1
        return np.asarray(vectors, dtype=np.float32)

    def _fetch_remote(self, texts: list[str]) -> np.ndarray:
        api_key = os.environ.get("LINKER_EMBEDDING_API_KEY") or os.environ.get(
            "LINKER_LLM_API_KEY", ""
        )
        base = os.environ.get("LINKER_EMBEDDING_BASE_URL") or (self.run.llm.base_url or "")
        if not api_key or not base:
            raise RuntimeError(
                "no embedding transport: set LINKER_EMBEDDING_BASE_URL and LINKER_EMBEDDING_API_KEY "
                "(or LINKER_LLM_BASE_URL/LINKER_LLM_API_KEY), or set run.llm.local: true"
            )
        body: dict[str, Any] = {"model": self.model, "input": texts}
        if self.dim:
            body["dimensions"] = self.dim
        r = self._http.post(
            f"{base.rstrip('/')}/embeddings",
            json=body,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        r.raise_for_status()
        data = r.json()["data"]
        order = [d["index"] for d in data]
        vectors = np.array(
            [d["embedding"] for d in sorted(data, key=lambda d: d["index"])], dtype=np.float32
        )
        assert order == sorted(order)
        self.remote_calls += 1
        return vectors

    def _fetch(self, texts: list[str]) -> np.ndarray:
        if self.run.llm.local:
            return self._fetch_local(texts)
        return self._fetch_remote(texts)

    def embed(self, lane: str, texts: list[str], units: int = 0) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array of L2-normalised vectors."""
        cache: dict[int, np.ndarray] = {}
        missing: dict[str, list[int]] = {}
        for i, text in enumerate(texts):
            key = self._cache_key(lane, text)
            cached = self.store.cache_get(key)
            if cached is not None:
                cache[i] = np.frombuffer(cached, dtype=np.float32)
            else:
                missing.setdefault(text, []).append(i)
        if missing:
            unique = list(missing)
            batches = [
                unique[i : i + self.settings.batch_size]
                for i in range(0, len(unique), self.settings.batch_size)
            ]
            with ThreadPoolExecutor(max_workers=self.settings.max_concurrency) as pool:
                results = list(pool.map(self._fetch, batches))
            for batch, vectors in zip(batches, results, strict=True):
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                vectors = vectors / np.clip(norms, 1e-9, None)
                for text, vector in zip(batch, vectors, strict=True):
                    vector = vector.astype(np.float32)
                    self.store.cache_put(self._cache_key(lane, text), "embedding", vector.tobytes())
                    for i in missing[text]:
                        cache[i] = vector
        if not cache:
            raise RuntimeError(f"embedding lane {lane!r} produced no vectors (texts={len(texts)})")
        dim = len(next(iter(cache.values())))
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, vector in cache.items():
            out[i] = vector
        return out


def event_key_text(event_key: Any) -> str:
    if event_key is None:
        return ""
    return " | ".join(
        [event_key.key_string(), ", ".join(event_key.entities), ", ".join(event_key.versions)]
    )


def full_text(unit: dict, paragraphs: int = 2) -> str:
    """``title + first two paragraphs`` of the unit body."""
    blocks = [b.strip() for b in unit["text"].split("\n") if b.strip()]
    # Paragraphs are separated by blank lines; fall back to the first sentences if not.
    paras: list[str] = []
    buffer: list[str] = []
    for line in unit["text"].split("\n"):
        if line.strip():
            buffer.append(line.strip())
        elif buffer:
            paras.append(" ".join(buffer))
            buffer = []
            if len(paras) == paragraphs:
                break
    if buffer and len(paras) < paragraphs:
        paras.append(" ".join(buffer))
    lede = "\n".join(paras) if paras else "\n".join(blocks)[:1200]
    return f"{unit['title']}\n{lede}"[:3000]


def lane_inputs(unit: dict, event_key: Any) -> dict[str, str]:
    return {
        "full": full_text(unit),
        "title": unit["title"],
        "key": event_key_text(event_key)
        if event_key is not None
        else unit["title"] + "\n" + unit["text"][:800],
    }
