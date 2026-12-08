"""LLM client: OpenAI-compatible chat completions, SQLite-backed disk cache, call log.

Every call is cached on ``sha256(stage + PROMPT_REVISION + model + normalised_input)`` and
every *network* call is appended to the store's ``llm_calls`` table (also mirrored to
``cache/llm_calls.jsonl``). Temperature is 0 everywhere and the seed is fixed in config.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .config import RunSettings
from .store import Store

_transcript_lock = threading.Lock()

# Bumped by hand when a prompt or parser changes, so stale cached JSON is not reused. It is not
# configuration: results are not compared across versions.
PROMPT_REVISION = "2026-12-07"


class LLMError(RuntimeError):
    pass


def cache_key(stage: str, model: str, payload: dict[str, Any]) -> str:
    blob = json.dumps(
        {"stage": stage, "revision": PROMPT_REVISION, "model": model, "input": payload},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class CallLog:
    def __init__(self, store: Store, path: Path):
        self.store = store
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cached = 0
        self.failed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency_ms = 0
        self.per_stage: dict[str, dict[str, int]] = {}

    def record(self, **row: Any) -> None:
        self.store.log_llm_call(
            stage=row["stage"],
            model=row["model"],
            cache_key=row["cache_key"],
            attempts=row["http_attempts"],
            prompt_tokens=row.get("prompt_tokens"),
            completion_tokens=row.get("completion_tokens"),
            latency_ms=row["latency_ms"],
        )
        with _transcript_lock, self.path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        self.calls += 1
        prompt = row.get("prompt_tokens") or 0
        completion = row.get("completion_tokens") or 0
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.latency_ms += row.get("latency_ms") or 0
        stage = self.per_stage.setdefault(
            row["stage"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )
        stage["calls"] += 1
        stage["prompt_tokens"] += prompt
        stage["completion_tokens"] += completion

    def summary(self) -> dict:
        return {
            "http_calls": self.calls,
            "cached_calls": self.cached,
            "failed_calls": self.failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "per_stage": self.per_stage,
        }


class ChatClient:
    def __init__(
        self, run: RunSettings, store: Store, log: CallLog, http: httpx.Client | None = None
    ):
        self.run = run
        self.model = run.llm_model
        self.settings = run.llm
        self.store = store
        self.log = log
        self._http = http
        self._local_model = None
        self._local_lock = threading.Lock()

    # -- transport --------------------------------------------------------------------

    def _remote(self, messages: list[dict], temperature: float = 0.0) -> dict:
        api_key = os.environ.get(self.settings.api_key_env, "")
        if not self.settings.base_url:
            raise LLMError(
                "run.llm.base_url is not set; either set it to an OpenAI-compatible /v1 endpoint "
                "or keep imported cache results (no network call allowed)"
            )
        if not api_key:
            raise LLMError(f"environment variable {self.settings.api_key_env} is not set")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "seed": self.run.seed,
            "response_format": {"type": "json_object"},
        }
        client = self._http or httpx.Client(timeout=self.settings.timeout_s)
        try:
            r = client.post(
                f"{self.settings.base_url.rstrip('/')}/chat/completions", json=body, headers=headers
            )
        finally:
            if self._http is None:
                client.close()
        if r.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"{r.status_code}: {r.text[:300]}", request=r.request, response=r
            )
        data = r.json()
        usage = data.get("usage") or {}
        return {
            "content": data["choices"][0]["message"]["content"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }

    def _local(self, messages: list[dict], temperature: float = 0.0) -> dict:
        from transformers import pipeline

        with self._local_lock:
            if self._local_model is None:
                self._local_model = pipeline("text-generation", model=self.model, device_map="auto")
        out = self._local_model(
            messages, max_new_tokens=700, do_sample=False, return_full_text=False
        )
        content = out[0]["generated_text"]
        return {"content": content, "prompt_tokens": None, "completion_tokens": None}

    # -- cached call ------------------------------------------------------------------

    def call_json(self, *, stage: str, messages: list[dict]) -> dict:
        key = cache_key(stage, self.model, {"messages": messages})
        cached = self.store.cache_get(key)
        if cached is not None:
            self.log.cached += 1
            return json.loads(cached)
        attempts = 0
        started = time.monotonic()
        last_error: Exception | None = None
        while attempts < self.settings.max_retries:
            attempts += 1
            try:
                result = self._local(messages) if self.settings.local else self._remote(messages)
                latency = int((time.monotonic() - started) * 1000)
                self.log.record(
                    stage=stage,
                    model=self.model,
                    cache_key=key,
                    http_attempts=attempts,
                    prompt_tokens=result["prompt_tokens"],
                    completion_tokens=result["completion_tokens"],
                    latency_ms=latency,
                )
                payload = {"content": result["content"]}
                self.store.cache_put(key, "llm", json.dumps(payload).encode())
                return payload
            except Exception as exc:  # noqa: BLE001 - retried below, re-raised when exhausted
                last_error = exc
                time.sleep(min(2**attempts, 10))
        self.log.failed += 1
        raise LLMError(f"LLM call failed after {attempts} attempts: {last_error}")


def parse_json_content(content: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences and leading prose."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text.strip("`")
        text = text.removeprefix("json").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value
