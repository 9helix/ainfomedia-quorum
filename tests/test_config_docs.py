"""The per-feed key table in docs/config.md must match feeds.yaml.

The table is the place that answers "which source needs which key, and why", so a feed key that
is added, removed or changed without a line in the docs makes it a lie. Parsing the Markdown is
deliberate: the test asserts the document, not a copy of it held in Python.
"""

from __future__ import annotations

import re
from pathlib import Path

from linker.config import Feed, load_config

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "config.md"
FEEDS = ROOT / "feeds.yaml"

# Identity keys, listed in the key table above rather than in the per-feed table.
_NOT_PER_FEED = {"name", "url", "enabled"}


def _claimed_keys(feed: Feed) -> set[str]:
    """Keys whose value differs from a bare ``Feed``, i.e. what this feed actually sets."""
    default = Feed.model_validate({"name": "x"}).model_dump()
    values = feed.model_dump()
    return {k for k, v in values.items() if v != default.get(k) and k not in _NOT_PER_FEED}


def _documented() -> dict[str, set[str]]:
    """Read the first table of the "Which feed sets which key" section."""
    after = DOCS.read_text().split("### Which feed sets which key", 1)[1]
    rows: dict[str, set[str]] = {}
    for line in after.splitlines():
        if line.startswith("### "):
            break
        if not line.startswith("|"):
            if rows:  # the table ended; the second table belongs to the module list
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or cells[0] in ("feed", "") or set(cells[0]) <= set("-: "):
            continue
        name = {"The Batch": "The Batch (DeepLearning.ai)"}.get(cells[0], cells[0])
        rows[name] = set(re.findall(r"`([a-z_]+)(?::[^`]*)?`", cells[1]))
    return rows


def test_per_feed_table_lists_every_feed():
    config = load_config(FEEDS)
    assert set(_documented()) == {f.name for f in config.feeds}


def test_per_feed_table_keys_match_feeds_yaml():
    config = load_config(FEEDS)
    documented = _documented()
    for feed in config.feeds:
        assert documented[feed.name] == _claimed_keys(feed), (
            f"{feed.name}: docs say {sorted(documented[feed.name])}, "
            f"feeds.yaml sets {sorted(_claimed_keys(feed))}"
        )
