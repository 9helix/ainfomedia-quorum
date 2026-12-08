"""LLM spend for a run: tokens, list price, discount, total and average cost.

Prices are read from the provider's model list (``metadata.pricing`` is per 1M tokens, in USD,
at list rate; ``discount`` is the fraction off, e.g. 0.51 for 51% off) so a run is priced at what
the API actually charges rather than a number copied from a page months ago. The call itself is
cached to ``cache/pricing.json``; ``run.llm.price_*`` overrides any value when set.

Only successful network calls have tokens and cost; cached calls replay a stored response and
cost nothing, which is why the two are reported separately.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

CACHE_TTL_S = 24 * 3600


def _pricing_url(base_url: str | None) -> str | None:
    if not base_url:
        return None
    return base_url.rstrip("/") + "/models"


def fetch_pricing(base_url: str | None, api_key: str, model: str, cache_dir: Path) -> dict | None:
    """``{"input": x, "output": y, "cache_read": z, "discount": d}`` per 1M tokens, or None.

    ``None`` means "unknown": no endpoint, no price published, or the request failed. The report
    then shows tokens without a cost instead of inventing one.
    """
    url = _pricing_url(base_url)
    if url is None:
        return None
    cache_path = cache_dir / "pricing.json"
    try:
        if cache_path.exists() and time.time() - cache_path.stat().st_mtime < CACHE_TTL_S:
            cached = json.loads(cache_path.read_text())
            if model in cached:
                return cached[model]
    except (OSError, ValueError):
        pass
    try:
        r = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
        r.raise_for_status()
        entry = next((m for m in r.json().get("data", []) if m.get("id") == model), None)
    except (httpx.HTTPError, ValueError):
        return None
    if entry is None:
        return None
    meta = entry.get("metadata") or {}
    raw = meta.get("pricing") or {}
    if not raw:
        return None
    pricing = {
        "input": float(raw.get("input_tokens", 0)),
        "output": float(raw.get("output_tokens", 0)),
        "cache_read": float(raw.get("cache_read_tokens", 0)),
        "discount": float(meta.get("discount") or 0.0),
        "list": {
            k: raw.get(v)
            for k, v in (
                ("input", "input_tokens"),
                ("output", "output_tokens"),
                ("cache_read", "cache_read_tokens"),
            )
        },
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        existing[model] = pricing
        cache_path.write_text(json.dumps(existing, indent=2))
    except OSError:
        pass
    return pricing


def resolve_pricing(config) -> dict | None:
    """The pricing to use: an explicit ``run.llm.price_*`` override wins over the provider's."""
    llm = config.run.llm
    if llm.price_input is not None and llm.price_output is not None:
        return {
            "input": llm.price_input,
            "output": llm.price_output,
            "cache_read": llm.price_cache_read or 0.0,
            # An override is the rate to charge, so no discount is applied on top.
            "discount": 0.0,
            "list": {
                "input": llm.price_input,
                "output": llm.price_output,
                "cache_read": llm.price_cache_read,
            },
            "source": "feeds.yaml run.llm.price_*",
        }
    import os

    api_key = os.environ.get(llm.api_key_env, "")
    pricing = fetch_pricing(llm.base_url, api_key, config.run.llm_model, config.run.cache_dir)
    if pricing is not None:
        pricing["source"] = "provider model list"
    return pricing


def cost_usd(prompt_tokens: int, completion_tokens: int, pricing: dict) -> float:
    """Billable cost: list price less the provider's discount, per 1M tokens."""
    rate = 1.0 - pricing.get("discount", 0.0)
    per_m = (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000
    return per_m * rate
