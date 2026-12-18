"""Discussion threads appended to an item's body.

Implemented for Hacker News only. The shapes assumed below are HN's: a ``kids`` reply list, a
``time`` in seconds, a ``score``, and removed comments marked with the literal ``[dead]``. A
second site with an item API would generalise this; until then the assumptions are listed here
rather than spread through the codebase.

An ``Ask HN`` item is a question, and the answers live in the thread, so the comments are the
article. For any other item the comments are people reacting to a page ingest already fetches,
so they are noise and are not fetched at all.

A ``Tell HN`` item is a self-post as well, but the comments are discussion around it rather than
the answer, so it matches neither rule: no thread is fetched. Its item page extracts to the same
text (measured: 0.97-0.999 similarity), so nothing has to stop ``ensure_fulltext`` from visiting it.

The thread is read through the item API (``.../v0/item/<id>.json``), which returns one JSON
object per item with ``kids`` holding the reply ids. Replies are fetched breadth-first, ranked
by HN's own comment order (``(points + 1) / (age_hours + 1)^1.5``) and rendered as plain text
with an indent per nesting level:

    Why is everyone building tools nobody uses?

    Comment 1 (author, 42 points): The demos all end with "here is where you can download it".
      Comment 1.1 (reply-author, 7 points): Same on my team.

Two costs shape the code. Every item is one HTTP request, so ranking is only ever done over
items already loaded, and only the top ``max_comments`` replies of a parent are expanded;
otherwise a 300-reply question would be 300 requests at one per second. And HN marks removed
comments with the literal text ``[dead]``, which must never reach the article body.

Comments are stored as plain text, so the segmenter cannot read a ``<p>`` inside a comment as a
paragraph break of the item.
"""

from __future__ import annotations

import json
import re
import time

import httpx

from .config import FeedComments
from .textutil import unescape_until_stable

TAGS_RE = re.compile(r"<[^>]+>")
PARA_RE = re.compile(r"<p\s*/?>", re.IGNORECASE)
WS_RE = re.compile(r"\s+")
# HN's placeholders for removed content, and the marker its own API uses for such items.
DEAD_RE = re.compile(r"\[(?:dead|flagged|deleted)\]", re.IGNORECASE)


# hnrss ends every entry with its own statistics (<p>Comments URL: …</p><p>Points: …</p>
# <p># Comments: …</p>, sometimes after an <hr>). This is the feed's markup, not HN's item API,
# but it is the same source, so it lives here rather than in the generic ingest module.
# "Article URL:" is left alone: on a link post it is the only text in the feed, and the fulltext
# stage replaces it with the page.
HN_STATS_RE = re.compile(
    r"(?:<hr\s*/?>)?\s*<p>\s*Comments URL:.*?</p>\s*<p>\s*Points:.*?</p>"
    r"\s*<p>\s*# Comments:.*?</p>",
    re.DOTALL | re.IGNORECASE,
)


def strip_feed_noise(html: str) -> str:
    """Drop hnrss's own statistics footer from an entry's raw markup."""
    return HN_STATS_RE.sub("", unescape_until_stable(html)).strip()


def thread_id(url: str, spec: FeedComments) -> str | None:
    """The thread id from an item URL, e.g. ``item?id=50908326`` → ``"50908326"``."""
    match = re.search(spec.item_id_regex, url)
    return match.group(1) if match else None


def wants_thread(title: str, spec: FeedComments) -> bool:
    return re.search(spec.include_title_regex, title) is not None


def plain_text(html: str | None) -> str:
    """HN stores comment text as HTML with pre-escaped entities: reduce it to one clean line."""
    if not html:
        return ""
    if DEAD_RE.fullmatch(html.strip()):
        return ""
    text = PARA_RE.sub(" ", html)
    text = TAGS_RE.sub(" ", text)
    # Entities arrive escaped once ("&amp;#x27;"), so one unescape is not enough.
    text = unescape_until_stable(text)
    return WS_RE.sub(" ", text).strip()


def rank(items: list[dict], now: float) -> list[dict]:
    """Items in HN comment order: a fresh, well-voted reply first, an old one last."""

    def score(item: dict) -> float:
        age_h = max(0.0, (now - float(item.get("time") or now)) / 3600.0)
        return (float(item.get("score") or 0) + 1) / (age_h + 1) ** 1.5

    return sorted(items, key=lambda item: (-score(item), int(item.get("id") or 0)))


class ThreadFetcher:
    """Read one item's thread, caching every item so a re-run makes no requests."""

    def __init__(self, spec: FeedComments, store, client: httpx.Client, min_interval_s: float):
        self.spec = spec
        self.store = store
        self.client = client
        self.min_interval = min_interval_s
        self._last_request = 0.0
        self.requests = 0
        self._loaded: dict[int, dict | None] = {}

    def _item(self, item_id: int) -> dict | None:
        if item_id in self._loaded:
            return self._loaded[item_id]
        key = f"hn_item:{item_id}"
        payload: dict | None = None
        cached = self.store.cache_get(key)
        if cached is not None:
            payload = _decode(cached)
        if payload is None:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.client.get(self.spec.api_url.format(id=item_id))
            finally:
                self._last_request = time.monotonic()
                self.requests += 1
            if r.status_code == 200:
                payload = _decode(r.content)
                if payload is not None:
                    self.store.cache_put(key, "hn_item", r.content)
        self._loaded[item_id] = payload
        return payload

    def _replies(self, parent: dict, limit: int, now: float) -> list[dict]:
        """The best ``limit`` visible replies of ``parent``, loading at most ``limit * 2`` items.

        The multiplier covers removed comments, which arrive with the literal text ``[dead]``
        and cost a request each before they can be skipped. Ranking therefore happens over that
        bounded window rather than the whole thread: a 300-reply question has replies far past
        the window, and each extra candidate is a request at one per second.
        """
        kids = [(int(k)) for k in parent.get("kids") or []][: limit * 2]
        loaded = [item for item in (self._item(kid) for kid in kids) if _comment(item)]
        return rank(loaded, now)[:limit]

    def thread(self, item_id: str) -> str:
        """The thread of ``item_id`` as plain text, or "" when it has no readable comments."""
        root = self._item(int(item_id))
        if not root:
            return ""
        now = time.time()
        # The story's own body is the article already; only its replies are read here.
        first = [
            item
            for item in self._replies(root, self.spec.max_comments, now)
            if plain_text(item.get("text"))
        ]
        queue: list[tuple[dict, int, str]] = [(item, 1, str(n)) for n, item in enumerate(first, 1)]
        lines: list[str] = []
        remaining = self.spec.min_chars
        taken = 0
        while queue and taken < self.spec.max_comments and remaining > 0:
            item, depth, path = queue.pop(0)
            text = plain_text(item.get("text"))
            if not text:
                continue
            taken += 1
            indent = "  " * (depth - 1)
            author = item.get("by") or "anonymous"
            points = int(item.get("score") or 0)
            lines.append(f"{indent}Comment {path} ({author}, {points} points): {text}")
            remaining -= len(text)
            if depth >= self.spec.max_depth:
                continue
            visible = [
                reply
                for reply in self._replies(item, self.spec.max_comments, now)
                if plain_text(reply.get("text"))
            ]
            for n, reply in enumerate(visible, 1):
                queue.append((reply, depth + 1, f"{path}.{n}"))
        return "\n".join(lines)


def _comment(item: dict | None) -> bool:
    return bool(item) and item.get("type") == "comment" and not item.get("dead")


def _decode(raw: bytes) -> dict | None:
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def with_thread(body_text: str, thread: str) -> str:
    """``body_text`` plus the thread below it, as one plain-text section."""
    if not thread.strip():
        return body_text
    return f"{body_text}\n\n{thread}".strip()
