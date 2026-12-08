"""Stage 2: split articles into units.

Feeds with ``separator_regex: null`` yield exactly one unit per article (block_index 0, 1:1).
Feeds with a separator yield ``n >= 1`` units (1:M); the separator only cuts at a story
boundary (see ``boundary.py``).

Separators are matched against the **segmentation text** (``textutil.segment_text``), stored as
``articles.seg_text`` at ingest: one paragraph per block, a heading keeps its level as ``##`` and
``<strong>``/``<b>`` become ``**…**``, so a regex can see HTML structure without seeing markup.
The unit text is built from the same layer, so what is cut here is what is keyed and embedded.
"""

from __future__ import annotations

import hashlib
import re

from .boundary import separator_decision
from .config import Config
from .store import Store

MIN_UNIT_WORDS = 25
_SENTENCE_END = re.compile(r"[.!?…”\"')\]]\s*$")


def normalise_title(title: str) -> str:
    """Turn a newsletter headline (``Name says X: detail``) into a compact title."""
    title = re.sub(r"^[\W_]+", "", title.strip())
    title = re.sub(
        r"^[\W_]+",
        "",
        re.sub(r"^(import ai|the batch)\s*\d+\s*:\s*", "", title, flags=re.IGNORECASE),
    )
    parts = [p.strip(" ,.;") for p in re.split(r"\s*;\s*|\s*:\s*", title)]
    parts = [p for p in parts if p]
    if len(parts) > 1 and len(parts[0]) >= 8:
        return parts[0][:200]
    return title[:200]


def match_separator(line: str, separator_regex: str) -> bool:
    """Whether this line is a story boundary."""
    return separator_decision(line, separator_regex)[0]


def _unit_text(title: str, block: str) -> str:
    """What the analyser will actually see: the unit title plus its body."""
    return title + "\n" + block


def separator_at_edges(text: str, separator_regex: str | None) -> bool:
    """True if the separator appears in the first or last line of the body (or the body is
    empty). Such a miss is an edge artefact, not a failed segmentation."""
    if separator_regex is None:
        return True
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return True
    return any(match_separator(line, separator_regex) for line in (lines[0], lines[-1]))


def _first_paragraph(text: str) -> str:
    for paragraph in text.split("\n\n"):
        stripped = paragraph.strip()
        if stripped:
            return stripped
    for line in text.split("\n"):
        if line.strip():
            return line.strip()
    return ""


def _looks_like_headline(line: str) -> bool:
    words = line.split()
    if not words or len(words) > 25:
        return False
    if len(words) == 1 and not line.rstrip(":").isupper():
        return False  # a lone word is a byline/pull-quote fragment, not a headline
    return not _SENTENCE_END.search(line)


def _headline(block: str) -> str:
    """A short first paragraph that is not a sentence, e.g. ``Tech Tales:`` or a story slug."""
    first = _first_paragraph(block)
    if not first or first.startswith(("…", "...")):
        return ""
    line = first.split("\n")[0].strip()
    if line.startswith("**") and len(line) > 4 and line[2:].rstrip().endswith("**"):
        line = line[2:].rstrip()[:-2].strip()  # "**The must-reads**" is the story title
    if not _looks_like_headline(line):
        return ""
    return normalise_title(line.rstrip(":").strip())


def split_blocks(text: str, separator_regex: str | None) -> tuple[list[str], list[str]]:
    """Return ``(block_texts, titles)``. A unit whose block has no headline gets ``""``."""
    text = text.strip()
    if not text:
        return [], []
    if separator_regex is None:
        return [text], [""]
    parts: list[tuple[list[str], str]] = [([], "")]
    for line in text.split("\n"):
        matched, cut_at, headline = separator_decision(line, separator_regex)
        if not matched:
            parts[-1][0].append(line)
            continue
        parts.append(([], headline))
        cut = line[cut_at:].strip()
        if cut:
            parts[-1][0].append(cut)
    out, titles = [], []
    for lines, headline in parts:
        block = "\n".join(lines).strip()
        if block:
            out.append(block)
            from_marker = (
                normalise_title(headline.strip("*").strip()) if "**" in headline else headline
            )
            titles.append(_headline(block) or from_marker)
    return out, titles


def unit_id_for(article_id: str, block_index: int) -> str:
    return hashlib.sha1(f"{article_id}:{block_index}".encode()).hexdigest()[:16]


def segment_article(
    row, separator_regex: str | None, max_unit_chars: int
) -> tuple[list[dict], str | None]:
    """Return ``(units, exclusion_reason)`` for one article."""
    article_id = row["article_id"]
    body = _body_for_segmentation(row)
    blocks, titles = split_blocks(body, separator_regex)
    if not blocks:
        return (
            [
                {
                    "unit_id": unit_id_for(article_id, 0),
                    "article_id": article_id,
                    "block_index": 0,
                    "title": row["title"],
                    "text": "",
                    "segmentation_failed": True,
                }
            ],
            "empty_body",
        )
    if separator_regex is None:
        assert len(blocks) == 1, f"no separator must yield exactly one block, got {len(blocks)}"
        titles = [row["title"]]

    if (
        separator_regex is not None
        and len(blocks) == 1
        and len(_unit_text(row["title"], blocks[0])) > max_unit_chars
        and not separator_at_edges(body, separator_regex)
    ):
        # Separator configured but nothing matched and the article is too big to key as one unit.
        return (
            [
                {
                    "unit_id": unit_id_for(article_id, 0),
                    "article_id": article_id,
                    "block_index": 0,
                    "title": row["title"],
                    "text": blocks[0][:max_unit_chars],
                    "segmentation_failed": True,
                }
            ],
            "segmentation_failed",
        )

    units = []
    for index, block in enumerate(blocks):
        title = titles[index] if titles[index] else row["title"]
        units.append(
            {
                "unit_id": unit_id_for(article_id, index),
                "article_id": article_id,
                "block_index": index,
                "title": title,
                "text": block[:max_unit_chars],
                "segmentation_failed": False,
            }
        )
    return units, None


def _body_for_segmentation(row) -> str:
    """The segmentation text when the row carries one, else plain body text (older rows)."""
    keys = row.keys()
    return (row["seg_text"] if "seg_text" in keys and row["seg_text"] else None) or row["body_text"]


def _segment_blocks(row, separator_regex: str | None) -> list[str]:
    blocks, _ = split_blocks(_body_for_segmentation(row), separator_regex)
    return blocks


def run_segment(config: Config, store: Store) -> dict:
    feeds = {f.name: f for f in config.feeds}
    articles = store.articles()
    if not articles:
        raise RuntimeError("segmentation found no articles; run ingest first")
    stats: dict = {
        "articles": len(articles),
        "resegmented": 0,
        "units": 0,
        "exclusions": {},
        "separator_matched": {},
        "separator_missed": {},
        "short_blocks": 0,
    }
    for row in articles:
        feed = feeds.get(row["source_name"])
        if feed is None:
            store.log_skip(row["source_name"], "feed_not_in_config", row["title"][:80])
            continue
        separator = feed.separator_regex
        feed_floor = feed.min_article_words
        min_words = config.ingest.min_article_words if feed_floor is None else feed_floor
        if min_words and len(row["body_text"].split()) < min_words:
            # Too little text to tell which event an article is about (and a newsletter block
            # that failed to split shows up the same way): drop it before it costs an LLM call.
            store.log_skip(
                feed.name, "too_short", f"{len(row['body_text'].split())}w {row['title'][:70]}"
            )
            store.replace_units(row["article_id"], [])
            stats["exclusions"]["too_short"] = stats["exclusions"].get("too_short", 0) + 1
            continue
        existing = store.conn.execute(
            "SELECT text, block_index, segmentation_failed FROM units "
            "WHERE article_id = ? ORDER BY block_index",
            (row["article_id"],),
        ).fetchall()
        if existing:
            # The text is what decides: a separator change or a full-text replacement changes
            # the cut, so anything but identical block text is re-cut.
            current_blocks = _segment_blocks(row, separator)
            # Compare on a prefix: units are truncated to max_unit_chars by design.
            trunc = [b[: config.run.max_unit_chars] for b in current_blocks]
            failed = len(existing) == 1 and existing[0]["segmentation_failed"]
            # A failed article stores its block cut short, so a prefix is all it can match.
            cut = [t[: len(existing[0]["text"])] for t in trunc] if failed else trunc
            unchanged = len(existing) == len(cut) and all(
                e["text"] == t for e, t in zip(existing, cut, strict=True)
            )
            if unchanged:
                stats["units"] += len(existing)
                continue

        units, reason = segment_article(row, separator, config.run.max_unit_chars)
        store.replace_units(row["article_id"], units)
        stats["resegmented"] += 1
        stats["units"] += len(units)
        if separator is not None:
            key = "separator_matched" if len(units) > 1 else "separator_missed"
            stats[key][feed.name] = stats[key].get(feed.name, 0) + 1
        if reason is not None:
            stats["exclusions"][reason] = stats["exclusions"].get(reason, 0) + 1
            store.log_skip(feed.name, reason, row["title"][:80])
        if separator is not None:
            stats["short_blocks"] += sum(
                1
                for u in units
                if not u["segmentation_failed"] and len(u["text"].split()) < MIN_UNIT_WORDS
            )
    total_units = store.conn.execute("SELECT COUNT(*) FROM units").fetchone()[0]
    if total_units == 0:
        raise RuntimeError("segmentation produced zero units")
    stats["units_in_store"] = total_units
    return stats
