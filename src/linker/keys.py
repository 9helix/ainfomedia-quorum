"""Stage 3: event keys — one cached LLM call per unit.

The response is validated against ``schemas.EventKey``. One retry with a corrective message on
validation failure, then the unit is quarantined and logged. A malformed response must never
become an empty event key.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import ValidationError

from .config import Config
from .llm import ChatClient, parse_json_content
from .schemas import EventKey
from .store import Store

SYSTEM_PROMPT = """\
You are an extraction component in a news-linking pipeline. Given one news unit (a full article
or one section of a newsletter), extract the PRIMARY EVENT it reports.

Return ONLY a JSON object with exactly these fields:
{
  "event_keys": [
    {"actor": "...", "action": "...", "object": "...",
     "date": "YYYY-MM-DD or period", "outcome": "..."}
  ],
  "entities": ["..."],
  "versions": ["..."],
  "is_roundup": false
}

Definitions:
- event_keys: exactly one entry per distinct event the unit reports AHEAD: something that
  HAPPENED or WAS ANNOUNCED — a specific actor did a specific action to a specific object. One
  entry for a normal article. More than one entry ONLY if the unit itself covers several
  unrelated stories (e.g. a digest). Background facts, earlier milestones given as context and
  supporting events are NOT event keys.
- actor: the main subject of the unit performing the action (company, person, organisation,
  government, research team).
- action: a short verb phrase in the past tense ("released", "filed a lawsuit against", "raised").
- object: what the action was done to (product, person, topic, amount). Be specific; include the
  model/product name and version if given.
- date: the date the event happened or was announced, as YYYY-MM-DD, or a period like "2026-11"
  when only a period is known, or "" if unknown. Never invent a date.
- outcome: optional one-clause result/consequence ("" if none).
- entities: proper nouns that identify THE event itself: the actor, its products and partners,
  named people, places, benchmarks and laws central to this story. Do NOT list entities that
  only appear as comparisons, competitors or context.
- versions: version or model identifiers that name the object of the primary event (e.g.
  "GPT-5.1", "v2.3.0", "Android 16 QPR2"). Not versions merely mentioned for comparison.
  Empty list if none.
- is_roundup: true when the unit is a digest of several unrelated stories (the suggested signal
  is having more than one event_key).

- entities: only what identifies THIS unit's primary event. A newsletter section may name the
  newsletter's recurring sources (an arXiv page, a company blog); those are links, not entities.
- A newsletter's "Tech Tales" section is a short story: key it as that story's title/authorship.

Rules:
- If the unit reports a planned future event ("will launch"), the event is the announcement.
- Newsletters: the body may open with a welcome note or promotion; ignore it.
- Output valid JSON only, no markdown fences, no commentary."""

RETRY_NOTE = (
    "Your previous answer was rejected: {error}\n"
    "Return ONLY the JSON object with the required fields. Use exactly one event_key unless the "
    "unit really covers several unrelated stories."
)


def build_messages(title: str, text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"TITLE: {title}\n\nBODY:\n{text}"},
    ]


def parse_event_key(content: str) -> EventKey:
    payload = parse_json_content(content)
    payload.pop("_error", None)
    return EventKey.model_validate(payload)


def _key_unit(client: ChatClient, title: str, text: str) -> tuple[EventKey | None, str | None, int]:
    messages = build_messages(title, text)
    error = ""
    for attempt in range(2):
        stage = "event_key" if attempt == 0 else "event_key_retry"
        try:
            response = client.call_json(stage=stage, messages=messages)
            return parse_event_key(response["content"]), None, attempt
        except (ValidationError, ValueError, KeyError) as exc:
            error = str(exc)[:400]
        messages = [*messages, {"role": "user", "content": RETRY_NOTE.format(error=error)}]
    return None, f"invalid_event_key: {error}", 1


def run_event_keys(
    config: Config, store: Store, client: ChatClient, units: list[dict[str, Any]]
) -> dict:
    existing = store.all_event_keys()
    todo = [u for u in units if u["unit_id"] not in existing]
    stats: dict[str, Any] = {
        "units": len(units),
        "cached": len(units) - len(todo),
        "keyed": 0,
        "retried_ok": 0,
        "quarantined": 0,
    }

    def work(unit: dict) -> tuple[dict, EventKey | None, str | None, int]:
        return unit, *_key_unit(client, unit["title"], unit["text"])

    keys: dict[str, EventKey | None] = {}
    errors: dict[str, str] = {}
    if todo:
        with ThreadPoolExecutor(max_workers=config.run.llm.max_concurrency) as pool:
            for unit, key, error, attempts in pool.map(work, todo):
                if key is None:
                    stats["quarantined"] += 1
                    errors[unit["unit_id"]] = error or "unknown"
                    store.log_skip(
                        unit["source_name"], "event_key_quarantined", f"{unit['unit_id']}: {error}"
                    )
                else:
                    stats["keyed"] += 1
                    stats["retried_ok"] += attempts
                    keys[unit["unit_id"]] = key
                store.put_event_key(
                    unit["unit_id"],
                    "ok" if key is not None else "error",
                    key.model_dump() if key is not None else None,
                    error,
                )
    for unit in units:
        uid = unit["unit_id"]
        if uid in keys:
            continue
        row = store.get_event_key(uid)
        if row is None:
            errors[uid] = "missing_event_key"
        elif row["status"] == "ok":
            keys[uid] = EventKey.model_validate(json.loads(row["payload"]))
        else:
            errors[uid] = row["error"] or "unknown"

    roundups = [
        {
            "unit_id": unit["unit_id"],
            "article_id": unit["article_id"],
            "source_name": unit["source_name"],
            "title": unit["title"],
            "n_keys": len(keys[unit["unit_id"]].event_keys),
        }
        for unit in units
        if (key := keys.get(unit["unit_id"])) is not None and len(key.event_keys) > 1
    ]
    stats["roundups"] = len(roundups)
    stats["roundup_units"] = roundups
    stats["errors"] = errors
    stats["keys"] = {uid: key.model_dump() for uid, key in keys.items() if key is not None}
    return stats


def looks_like_roundup_title(title: str) -> bool:
    """Guard for the key stage: newsletter-style titles that list several stories.

    Not part of the decision; used only for a debug listing (``roundups`` summary row)."""
    return bool(re.search(r";.*;", title))
