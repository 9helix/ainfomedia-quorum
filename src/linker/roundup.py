"""Roundup units: re-segment when a separator applies, otherwise flag and exclude.

``len(event_keys) > 1`` (or ``is_roundup``) from the key stage means a unit carries several
unrelated events. For feeds with a separator that should never happen (the separator missed a
boundary), so the unit's own text is re-split and the new blocks are keyed. Feeds without a
separator cannot be re-split: such units are excluded from analysis and logged.
"""

from __future__ import annotations

import json

from .config import Config
from .segment import split_blocks, unit_id_for
from .store import Store

MAX_ROUNDUP_ROUNDS = 2

# A re-split only counts when it produces several pieces of real size. A `**bold**` lead-in or a
# table-cell heading is not sufficient evidence of a story boundary on its own (and a re-split
# that leaves most of the text in one piece has not found the story boundaries).
MIN_RESPLIT_BLOCKS = 3
MIN_RESPLIT_WORDS = 80
MAX_RESPLIT_PIECE = 0.5  # no single piece may hold more than this share of the unit


def roundup_units(store: Store) -> list[dict]:
    """Return the keyed units currently flagged as roundups."""
    rows = store.conn.execute(
        "SELECT e.unit_id, e.payload, u.article_id, u.title, a.source_name "
        "FROM event_keys e JOIN units u USING (unit_id) JOIN articles a USING (article_id) "
        "WHERE e.status = 'ok'"
    ).fetchall()
    out = []
    for row in rows:
        payload = json.loads(row["payload"])
        if len(payload.get("event_keys", [])) > 1 or payload.get("is_roundup"):
            out.append(dict(row) | {"n_keys": len(payload.get("event_keys", []))})
    return out


def resolve_roundups(config: Config, store: Store) -> list[dict]:
    """Re-split or quarantine every roundup unit. Returns ``(unit_id, reason)`` decisions."""
    separators = {f.name: f.separator_regex for f in config.feeds}
    decisions: list[dict] = []
    for _ in range(MAX_ROUNDUP_ROUNDS):
        pending = roundup_units(store)
        if not pending:
            break
        changed = False
        for item in pending:
            separator = separators.get(item["source_name"])
            unit = store.conn.execute(
                "SELECT * FROM units WHERE unit_id = ?", (item["unit_id"],)
            ).fetchone()
            blocks, titles = split_blocks(unit["text"], separator) if separator else ([], [])
            usable = [b for b in blocks if len(b.split()) >= MIN_RESPLIT_WORDS]
            total = max(1, len(unit["text"].split()))
            balanced = max((len(b.split()) for b in usable), default=0) <= MAX_RESPLIT_PIECE * total
            if separator is not None and len(usable) >= MIN_RESPLIT_BLOCKS and balanced:
                max_index = max(
                    (
                        r["block_index"]
                        for r in store.conn.execute(
                            "SELECT block_index FROM units WHERE article_id = ?",
                            (item["article_id"],),
                        ).fetchall()
                    ),
                    default=0,
                )
                pieces = [
                    (i, block)
                    for i, block in enumerate(blocks)
                    if len(block.split()) >= MIN_RESPLIT_WORDS
                ]
                new_units = [
                    {
                        "unit_id": unit_id_for(item["article_id"], max_index + 1 + offset),
                        "article_id": item["article_id"],
                        "block_index": max_index + 1 + offset,
                        "title": titles[index] or item["title"],
                        "text": block[: config.run.max_unit_chars],
                        "segmentation_failed": False,
                    }
                    for offset, (index, block) in enumerate(pieces)
                ]
                with store.tx() as conn:
                    conn.execute("DELETE FROM units WHERE unit_id = ?", (item["unit_id"],))
                for new_unit in new_units:
                    store.replace_units_new(new_unit)
                store.log_skip(
                    item["source_name"],
                    "roundup_resplit",
                    f"{item['unit_id']} -> {len(new_units)} units: {item['title'][:80]}",
                )
                decisions.append(
                    {
                        "unit_id": item["unit_id"],
                        "reason": "roundup_resplit",
                        "into": len(new_units),
                    }
                )
                changed = True
            else:
                with store.tx() as conn:
                    conn.execute(
                        "UPDATE units SET segmentation_failed = 1 WHERE unit_id = ?",
                        (item["unit_id"],),
                    )
                store.log_skip(
                    item["source_name"],
                    "roundup_excluded",
                    f"{item['unit_id']} ({item['n_keys']} keys) {item['title'][:80]}",
                )
                decisions.append({"unit_id": item["unit_id"], "reason": "roundup_excluded"})
        if not changed:
            break
    return decisions
