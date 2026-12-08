"""Text and URL normalisation helpers.

Body text comes in two layers and both are produced here:

* ``body_text`` — plain text (``normalise_body``): what the analyser and the LLM see.
* ``seg_text`` — the **segmentation text** (``segment_text``): one line per HTML block. Every
  ``<h1>``–``<h6>`` and every table-cell ``<strong>`` starts a new line, ``<br>`` stays a line
  break, every other tag (bold, italic, links) is stripped. Separator regexes are matched
  against this layer, never the raw payload, so a heading is visible as its own line while a
  bold lead-in inside a paragraph is still the start of that paragraph.

Feeds encode the same separator differently (``<br />***<br />`` for a Substack ``***``,
``&quot;&gt;`` for a blockquote marker), so everything is unescaped until stable first.
"""

from __future__ import annotations

import html
import math
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_BR_RE = re.compile(r"(?i)<br\s*/?>")
_P_END_RE = re.compile(r"(?i)</p\s*>")
_STRONG_RE = re.compile(r"(?is)<(?:strong|b)(?:\s[^>]*)?>(.*?)</(?:strong|b)\s*>")
# emails (The Batch) carry bold as a styled span around the bold text
_BOLD_SPAN_OPEN_RE = re.compile(
    r"(?is)<span(?=[^>]*font-weight\s*:\s*(?:bold|[6-9]00))(?=[^>]*\bcolor\s*:\s*#)"
    r"[^>]*>"  # a styled span *with a colour*: the same tag without one is not bold text
)
_BOLD_SPAN_CLOSE_RE = re.compile(r"(?i)</span\s*>")
_EM_RE = re.compile(r"(?is)</?em(?:\s[^>]*)?>")
_ANCHOR_RE = re.compile(r"(?is)</?a(?:\s[^>]*)?>")
_HAS_INLINE_RE = re.compile(
    r"(?is)</?(?:a|em|i|u|span|font|small|sup|sub|cite|abbr|code|kbd|mark|q|s|del|ins)"
    r"(?:\s[^>]*)?>"  # inline tags that are not bold: decoration, removed before bold is marked
)
_TAG_RE = re.compile(r"<[^>]+>")
# Container tags separate blocks in HTML regardless of whether the page closes its <p>s.
_SHORT_TAG_RE = re.compile(
    r"(?i)</?(?:p|div|section|article|header|footer|blockquote|ul|ol|dl|table|tr|hr|figure|"
    r"t[dh]|li)(?:\s[^>]*)?>"
)
_HEADING_RE = (
    re.compile(  # a heading keeps its level: "## Title" is the marker "##" on its own line
        r"(?is)<h([1-6])(?:\s[^>]*)?>(.*?)</h\1\s*>"
    )
)
_SPACES_RE = re.compile(r"[ \t\u00a0]{2,}")
_NEWLINES_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"\w+")

TRACKING_PARAMS = {"ref", "source", "fbclid", "gclid", "igshid", "mc_cid", "mc_eid"}


def unescape_until_stable(text: str, max_rounds: int = 5) -> str:
    previous = None
    for _ in range(max_rounds):
        if text == previous:
            break
        previous = text
        text = html.unescape(text)
    return text


def _clean_lines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def normalise_body(raw: str) -> str:
    """Turn a feed body (HTML, possibly double-encoded) into normalised plain text."""
    if not raw:
        return ""
    text = unescape_until_stable(raw)
    text = _BR_RE.sub("\n", text)
    text = _P_END_RE.sub("\n\n", text)
    text = _TAG_RE.sub("", text)
    return _clean_lines(text)


def truncate_words(text: str, max_words: int) -> str:
    """Cut at a word boundary (never mid-word, never mid-URL)."""
    words = text.split()
    if max_words <= 0 or len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def segment_text(raw: str) -> str:
    """One paragraph per block: a heading is its own block, a table cell its own block.

    The prose is the prose of ``normalise_body`` (blank-line spacing differs, and ``<strong>``
    and ``<b>`` become ``**…**`` so a regex can see a bold lead-in). Every tag that starts or ends
    a block — headings, ``<p>``, ``<div>``, list items, table cells — starts a new line.
    """
    if not raw:
        return ""
    text = unescape_until_stable(raw)
    text = _HEADING_RE.sub(  # inline tags stay, so "**…**" lines up exactly like paragraph bold
        lambda m: f"\n\n{'#' * int(m.group(1))} {m.group(2).strip()}\n", text
    )
    # emailed newsletters mark bold as a styled span (only spans carry a style); everywhere
    # else <strong>/<b> is bold, and decoration tags are dropped before bold is marked
    if _BOLD_SPAN_OPEN_RE.search(text):
        text = _BOLD_SPAN_OPEN_RE.sub("**", text)
        text = _BOLD_SPAN_CLOSE_RE.sub("**", text)
        text = _STRONG_RE.sub(
            lambda m: "**" + _HAS_INLINE_RE.sub("", m.group(1)).strip() + "**", text
        )
    else:
        text = _HAS_INLINE_RE.sub("", text)
        text = _STRONG_RE.sub(lambda m: "**" + m.group(1).strip() + "**", text)
    text = _BR_RE.sub("\n", text)
    text = _P_END_RE.sub("\n\n", text)
    text = _SHORT_TAG_RE.sub("\n\n", text)
    return _clean_lines(text)


def is_tracking_param(key: str) -> bool:
    key_lower = key.lower()
    return key_lower.startswith("utm_") or key_lower in TRACKING_PARAMS


def _strip_amp(path: str) -> str:
    path = path.removeprefix("/")
    if path.endswith("/amp"):
        path = path[: -len("/amp")]
    elif path.endswith(".amp.html"):
        path = path[: -len(".amp.html")] + ".html"
    elif path.endswith("amp/"):
        path = path[: -len("amp/")]
    return "/" + path if path else ""


def canonical_url(url: str) -> str:
    """Canonical form used to detect syndication: lowercase host, no www, no fragment,
    no tracking params, no trailing slash, AMP variants resolved."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return url
    scheme = (parts.scheme or "https").lower()
    if scheme not in ("http", "https"):
        return url
    host = (parts.hostname or "").lower().removeprefix("www.")
    netloc = host
    if port and port not in (80, 443):
        netloc = f"{host}:{port}"
    path = _strip_amp(parts.path or "").rstrip("/")
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not is_tracking_param(k)
    ]
    query.sort()
    return urlunsplit(("https", netloc, path, urlencode(query), ""))


def tokenize_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))
