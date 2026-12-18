"""Stage 0: fetch feeds, honour robots.txt, store raw articles (and full text).

One HTTP GET per feed (conditional when we have an ETag/Last-Modified), per-host rate
limiting, robots checks for every URL we touch, a real User-Agent. Full-text extraction is
cached in SQLite and only attempted for feeds that ask for it, so re-runs are offline.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import feedparser
import httpx
import trafilatura

from . import threads
from .config import Config, Feed
from .email_split import split_newsletter
from .store import Store, iso, utcnow
from .textutil import (
    canonical_url,
    normalise_body,
    segment_text,
    truncate_words,
    unescape_until_stable,
)
from .threads import ThreadFetcher

HREF_RE = re.compile(r'href=["\']([^"\']+)["\']')
TEASER_WORDS = 150
MIN_EXTRACTED_CHARS = 400
# A feed:content page with fewer words than this is a landing/stub page; use the feed body.
SPARSE_EXTRACT_WORDS = 40


def _apex_host(netloc: str) -> str:
    """``feed.alternativeto.net:80`` → ``alternativeto.net`` (the site robots.txt belongs to)."""
    host = netloc.split(":")[0]
    labels = host.split(".")
    return ".".join(labels[-2:]) if len(labels) > 2 else host


class HostLimiter:
    def __init__(self, rate: float) -> None:
        self.rate = rate
        self._last: dict[str, float] = defaultdict(float)

    def wait(self, url: str) -> None:
        if self.rate <= 0:
            return
        host = urlsplit(url).netloc.lower()
        earliest = self._last[host] + 1.0 / self.rate
        now = time.monotonic()
        if earliest > now:
            time.sleep(earliest - now)
            now = time.monotonic()
        self._last[host] = max(self._last[host], now)


class Fetcher:
    def __init__(self, config: Config):
        self.config = config
        self.limiter = HostLimiter(config.ingest.per_host_requests_per_second)
        self.client = httpx.Client(
            headers={"User-Agent": config.ingest.user_agent, "Accept-Encoding": "identity"},
            timeout=config.ingest.timeout_s,
            follow_redirects=True,
        )

    def close(self) -> None:
        self.client.close()

    def robots_allowed(self, url: str) -> bool:
        """Respect the site's robots.txt, read from its apex host (``example.net/robots.txt``).

        A robots.txt covers the whole site, so a feed on ``feed.example.net`` is governed by the
        apex file — asking the subdomain for its own ``/robots.txt`` only redirects, and can land
        on a CDN challenge that looks like a denial. A 401/403 from the apex is a real denial.
        """
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{_apex_host(parts.netloc)}"
        cache_path = (
            self.config.run.cache_dir
            / "robots"
            / f"{hashlib.sha256(origin.encode()).hexdigest()[:16]}.txt"
        )
        if (
            not cache_path.exists()
            or time.time() - cache_path.stat().st_mtime > self.config.ingest.robots_cache_s
        ):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            text = ""
            try:
                self.limiter.wait(origin)
                r = self.client.get(f"{origin}/robots.txt")
                if r.status_code == 200 and "html" not in r.headers.get("content-type", ""):
                    text = r.text
                elif r.status_code in (401, 403):
                    text = "User-agent: *\nDisallow: /\n"
            except httpx.HTTPError:
                text = ""
            cache_path.write_text(text)
        parser = RobotFileParser()
        parser.parse(cache_path.read_text().splitlines())
        return parser.can_fetch(self.config.ingest.user_agent, url)

    def get(self, url: str, headers: dict | None = None) -> httpx.Response:
        self.limiter.wait(url)
        return self.client.get(url, headers=headers)

    def page_for(self, url: str) -> tuple[str | None, str]:
        """``(html, reason)`` for an article page, cached on disk by URL under ``cache/pages``.

        The on-disk cache serves requests that never reach the network; the SQLite ``cache``
        table in ``store`` is the authoritative copy (it survives a cleared cache dir and is
        what ``--fresh`` semantics elsewhere assume). A successful page is reused indefinitely;
        an ``http_*``/``not_html`` answer is reused for ``page_cache_s`` before being retried,
        and transient errors are never cached.
        """
        digest = hashlib.sha256(url.encode()).hexdigest()
        path = self.config.run.cache_dir / "pages" / digest[:2] / f"{digest}.json"
        if path.exists() and time.time() - path.stat().st_mtime <= self.config.ingest.page_cache_s:
            payload = json.loads(path.read_text())
            return payload["html"], payload["reason"]
        html, reason = self._fetch_page(url)
        if not reason.startswith("transient:"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"url": url, "html": html, "reason": reason}))
        return html, reason

    def _fetch_page(self, url: str) -> tuple[str | None, str]:
        if not self.robots_allowed(url):
            return None, "robots_disallowed"
        try:
            r = self.get(url)
        except httpx.HTTPError as exc:
            return None, f"transient:{type(exc).__name__}"
        if r.status_code != 200:
            return None, f"http_{r.status_code}"
        if "html" not in r.headers.get("content-type", ""):
            return None, "not_html"
        return r.text, "ok"


# ---------------------------------------------------------------------------------------------
# Parsing


def fromisoformat_utc(raw: str) -> datetime:
    return datetime.fromisoformat(raw)


def parse_published(entry: dict) -> datetime | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        tm = entry.get(key)
        if tm:
            return datetime.fromtimestamp(calendar.timegm(tm), tz=UTC)
    for key in ("published", "updated"):
        raw = entry.get(key)
        if not raw:
            continue
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            try:
                dt = fromisoformat_utc(raw)
            except ValueError:
                continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    return None


def entry_body(entry: dict) -> str:
    content = entry.get("content") or []
    body = content[0]["value"] if content and content[0].get("value") else (
        entry.get("summary") or entry.get("description") or ""
    )
    return threads.strip_feed_noise(body)


def entry_url(entry: dict) -> str:
    if entry.get("link"):
        return entry["link"]
    for item in entry.get("links") or []:
        if item.get("rel") == "alternate" and item.get("href"):
            return item["href"]
    return ""


ABSOLUTE_HTTP_RE = re.compile(r"^https?://[^/\s]+", re.IGNORECASE)


def outbound_links(body_html: str) -> list[str]:
    """Canonical URLs of the http(s) links in the raw markup, in document order.

    Only absolute hrefs are kept. A relative one (``/about``) is site navigation or an asset,
    and its base URL is unknown here, so it would become ``https:///about`` — a host-less URL
    shared by every article of that site, which is boilerplate dressed up as evidence. Every
    relative href sampled across this corpus was chrome (category/tag nav, vote/reply links,
    fonts, sign-in), never an article.
    """
    links: list[str] = []
    seen: set[str] = set()
    for match in HREF_RE.finditer(unescape_until_stable(body_html)):
        href = match.group(1).strip()
        if not ABSOLUTE_HTTP_RE.match(href):
            continue
        canon = canonical_url(href)
        if not canon or canon in seen or not canon.startswith("https://"):
            continue
        seen.add(canon)
        links.append(canon)
    return links


def make_article_id(source_name: str, guid: str) -> str:
    return hashlib.sha1(f"{source_name}\n{guid}".encode()).hexdigest()[:16]


def feed_max_words(feed: Feed) -> int:
    return feed.fetch_fulltext_max_words or TEASER_WORDS


def story_url(email_url: str, n: int) -> str:
    """A distinct URL for story ``n`` of an email, or the email URL when it has no path to vary.

    Every story of an email shares one page, so the distinguishing part must be in the path:
    ``canonical_url`` drops the fragment (and query tracking), so ``page.html#story-2`` would
    collapse to ``page.html`` and ingest would deduplicate the other stories away.
    """
    if not email_url:
        return email_url
    if email_url.endswith(".html"):
        return f"{email_url[: -len('.html')]}/story-{n}.html"
    return f"{email_url.rstrip('/')}/story-{n}"


def newsletter_specs(feed_name: str, entries: list, store: Store) -> tuple[list[dict], int]:
    """Replace email entries with one entry per story (see ``email_split.py``).

    Returns ``(entries, stories_found)``. A promoted story keeps the email's publish date, gains
    ``:story-N`` on its id, and carries the story's own headline and HTML, so the rest of ingest
    is unchanged. An email without stories is dropped.
    """
    specs: list[dict] = []
    promoted = 0
    for entry in entries:
        stories = split_newsletter(entry_body(entry))
        if not stories:
            store.log_skip(feed_name, "newsletter_promo", (entry.get("title") or "")[:80])
            continue
        published = entry.get("published") or entry.get("updated") or ""
        link = entry_url(entry)
        for n, story in enumerate(stories, 1):
            specs.append(
                {
                    "id": f"{(entry.get('id') or link or entry.get('title'))}:story-{n}",
                    "link": story_url(link, n),
                    "title": story.headline,
                    "content": [{"value": story.html}],
                    "published": published,
                    "updated": published,
                }
            )
            promoted += 1
    return specs, promoted


def _article_row(
    feed: Feed, entry: dict, title: str, guid: str, published: datetime, duplicate_of: str | None
) -> dict:
    body = entry_body(entry)
    body_text = normalise_body(body)
    body_seg = segment_text(body)
    # A long feed body is stored whole. It used to be clipped to the teaser threshold
    # (feed_max_words) whenever the feed had a separator_regex configured, which cut ordinary
    # articles to ~150 words: Latent Space essays and MIT Technology Review pieces were stored at
    # 150-152 words and then dropped by ingest.min_article_words. Real roundups are handled where
    # they belong: the segmenter splits on the feed's markers, and the key stage flags a unit with
    # several event keys as a roundup (`roundup_excluded`).
    url_raw = entry_url(entry)
    return {
        "article_id": make_article_id(feed.name, guid),
        "source_name": feed.name,
        "guid": guid,
        "url_raw": url_raw,
        "url_canonical": canonical_url(url_raw),
        "title": title,
        "published_at": iso(published),
        "body_html": body,
        "body_text": body_text,
        "seg_text": body_seg,
        "text_source": "feed",
        "outbound_links": json.dumps(outbound_links(entry_body(entry))),
        "duplicate_of": duplicate_of,
        "first_seen_at": iso(utcnow()),
    }


def grab_feed(feed: Feed, config: Config, store: Store, fetcher: Fetcher) -> dict:
    """Fetch one feed and insert new articles. Returns a per-feed summary."""
    assert feed.url is not None
    summary = {
        "name": feed.name,
        "status": "ok",
        "entries": 0,
        "new": 0,
        "skip_title": 0,
        "skip_link": 0,
        "empty_body": 0,
        "stories": 0,
        "stale_older": 0,
        "dup_guid": 0,
        "dup_url": 0,
    }
    if not fetcher.robots_allowed(feed.url):
        store.log_skip(feed.name, "robots_disallowed", feed.url)
        store.set_feed_state(feed.name, feed.url, None, None, "robots_disallowed")
        summary["status"] = "robots_disallowed"
        return summary

    state = store.feed_state(feed.name)
    if state and state["last_fetch_at"]:
        age = (utcnow() - datetime.fromisoformat(state["last_fetch_at"])).total_seconds()
        if age < config.ingest.feed_read_cache_s:
            summary["status"] = "fresh_in_cache"
            return summary

    headers: dict[str, str] = {}
    if state and state["etag"]:
        headers["If-None-Match"] = state["etag"]
    if state and state["last_modified"]:
        headers["If-Modified-Since"] = state["last_modified"]
    etag = state["etag"] if state else None
    last_modified = state["last_modified"] if state else None

    try:
        response = fetcher.get(feed.url, headers=headers)
    except httpx.HTTPError as exc:
        store.log_skip(feed.name, "fetch_error", f"{type(exc).__name__}: {exc}")
        store.set_feed_state(feed.name, feed.url, etag, last_modified, "fetch_error")
        summary["status"] = "fetch_error"
        return summary

    if response.status_code == 304:
        store.set_feed_state(feed.name, feed.url, etag, last_modified, "not_modified")
        summary["status"] = "not_modified"
        return summary
    if response.status_code != 200:
        store.log_skip(feed.name, f"http_{response.status_code}", feed.url)
        store.set_feed_state(
            feed.name, feed.url, etag, last_modified, f"http_{response.status_code}"
        )
        summary["status"] = f"http_{response.status_code}"
        return summary

    parsed = feedparser.parse(response.content)
    if not parsed.entries:
        reason = "feed_parse_error" if parsed.bozo else "feed_empty"
        store.log_skip(feed.name, reason, str(getattr(parsed, "bozo_exception", "")))
        summary["status"] = reason
        return summary

    skip_re = re.compile(feed.skip_title_regex) if feed.skip_title_regex else None
    link_re = re.compile(feed.link_filter_regex, re.IGNORECASE) if feed.link_filter_regex else None
    cutoff = utcnow() - timedelta(days=config.ingest.max_age_days)
    pending: list[dict] = []
    fed_urls: set[str] = set()
    seen_guids: set[str] = set()
    entries = parsed.entries
    if feed.max_entries is not None:
        entries = entries[: feed.max_entries]  # feeds are newest first
    summary["dropped_older"] = len(parsed.entries) - len(entries)
    if feed.newsletter:
        entries, promoted = newsletter_specs(feed.name, entries, store)
        summary["stories"] = len(entries)
        if promoted == 0:
            store.log_skip(feed.name, "newsletter_no_stories", "email entries carried no stories")
    for entry in entries:
        summary["entries"] += 1
        title = " ".join((entry.get("title") or "").split())
        guid = (entry.get("id") or entry.get("guid") or entry_url(entry) or "").strip()
        if skip_re and skip_re.search(title):
            store.log_skip(feed.name, "skip_title_regex", title)
            summary["skip_title"] += 1
            continue
        if link_re and not link_re.search(entry_url(entry)):
            store.log_skip(feed.name, "skip_link_filter", f"{entry_url(entry)} {title[:60]}")
            summary["skip_link"] += 1
            continue
        published = parse_published(entry)
        if published is not None and published < cutoff:
            summary["stale_older"] += 1
            continue
        url_raw = entry_url(entry)
        if not guid or not url_raw or published is None:
            store.log_skip(
                feed.name,
                "missing_fields",
                f"guid={bool(guid)} link={bool(url_raw)} published={published is not None} title={title[:80]}",
            )
            continue
        if guid in seen_guids or store.article_exists(feed.name, guid):
            summary["dup_guid"] += 1
            continue
        seen_guids.add(guid)
        url_canon = canonical_url(url_raw)
        clash = store.first_article_by_url(url_canon)
        if clash is not None and clash["source_name"] != feed.name:
            store.log_skip(
                feed.name,
                "cross_source_url_collision",
                f"{feed.name} -> {clash['source_name']}: {url_canon}",
            )
        duplicate_of = (
            clash["article_id"]
            if clash is not None
            else ("pending:" + guid if url_canon in fed_urls else None)
        )
        if duplicate_of is not None:
            summary["dup_url"] += 1
            if duplicate_of.startswith("pending:"):
                store.log_skip(
                    feed.name, "duplicate_url_within_feed", f"{url_canon} title={title[:80]}"
                )
                continue
        fed_urls.add(url_canon)
        pending.append(_article_row(feed, entry, title, guid, published, duplicate_of))

    with store.tx():
        for row in pending:
            if store.conn.execute(
                "SELECT 1 FROM articles WHERE article_id = ?", (row["article_id"],)
            ).fetchone():
                continue
            if (
                not row["body_text"].strip()
                and not row["body_html"].strip()
                and not feed.fetch_fulltext
            ):
                # The entry carries no text and its feed never fetches pages: nothing can make a
                # unit from it. With fetch_fulltext the empty body is why the page is fetched,
                # so the article is kept (Hugging Face ships every entry with no body).
                store.log_skip(feed.name, "empty_body", f"{row['url_raw']} {title[:60]}")
                summary["empty_body"] += 1
                continue
            store.insert_article(row)
            summary["new"] += row["duplicate_of"] is None
    store.set_feed_state(
        feed.name,
        feed.url,
        response.headers.get("etag"),
        response.headers.get("last-modified"),
        "ok",
    )
    return summary


def run_ingest(config: Config, store: Store) -> dict:
    fetcher = Fetcher(config)
    try:
        enabled = [f for f in config.feeds if f.enabled]
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(enabled)))) as pool:
            summaries = list(pool.map(lambda f: grab_feed(f, config, store, fetcher), enabled))
    finally:
        fetcher.close()
    usable = [s for s in summaries if s["status"] in ("ok", "not_modified", "fresh_in_cache")]
    if not usable:
        raise RuntimeError(
            f"ingest produced no usable feed: {[(s['name'], s['status']) for s in summaries]}"
        )
    return {"feeds": summaries, "new_articles": sum(s["new"] for s in summaries)}


# ---------------------------------------------------------------------------------------------
# Full text (stage 1 of the incremental design: fetched once, cached in the store)


def _fulltext_key(url: str) -> str:
    return "fulltext:" + hashlib.sha256(url.encode()).hexdigest()


def fetch_fulltext(
    url: str, config: Config, store: Store, fetcher: Fetcher
) -> tuple[str | None, str]:
    """Return ``(html, reason)``. ``html`` is None when the page cannot or should not be fetched."""
    cached = store.cache_get(_fulltext_key(url))
    if cached is not None:
        payload = json.loads(cached)
        return payload["html"], payload["reason"]
    html, reason = fetcher.page_for(url)  # disk cache under cache/pages, then network
    if reason.startswith("transient:"):
        return None, reason  # do not cache transient failures
    store.cache_put(
        _fulltext_key(url), "fulltext", json.dumps({"html": html, "reason": reason}).encode()
    )
    return html, reason


def _extract(html: str, url: str) -> str:
    extracted = trafilatura.extract(
        html, url=url, include_comments=False, include_tables=False, favor_recall=True
    )
    return normalise_body(extracted or "")


def _improve_article(row, html: str, max_chars: int) -> tuple[str, str, str] | None:
    """``(html, body_text, outbound_links)`` when the page beats the feed body, else None.

    The page text is capped by the unit size (``run.max_unit_chars``), never by the teaser
    threshold that only decided whether to fetch: a full article must not be cut to 150 words.
    """
    text = _extract(html, row["url_raw"])
    extracted_words, feed_words = len(text.split()), len(row["body_text"].split())
    if extracted_words < SPARSE_EXTRACT_WORDS and feed_words > extracted_words:
        return None  # landing/stub page (e.g. a redirector): the feed body is the article
    if len(text) < MIN_EXTRACTED_CHARS or len(text) <= len(row["body_text"]):
        return None
    return html, text[:max_chars].rsplit(" ", 1)[0], json.dumps(outbound_links(html))


def _clip_feed_body(row, max_words: int) -> tuple[str, str] | None:
    """Clip a long feed body that sits behind a redirector instead of the article page."""
    if len(row["body_text"].split()) <= max_words:
        return None
    return truncate_words(row["body_text"], max_words), json.dumps(outbound_links(row["body_html"]))


def ensure_threads(config: Config, store: Store, articles: list) -> dict:
    """Append a feed's discussion thread to items whose title asks for it (Hacker News).

    Runs before ``ensure_fulltext``: the thread is appended to the feed body, and the item URL
    is the thread page itself, so there is no article page for the fulltext stage to replace it
    with. Every thread item is cached in the store, so a re-run makes no requests.
    """
    specs = {f.name: f.comments for f in config.feeds if f.enabled and f.comments is not None}
    stats = {
        "feeds": len(specs),
        "candidates": 0,
        "fetched": 0,
        "already": 0,
        "empty": 0,
        "requests": 0,
    }
    if not specs:
        return stats
    fetchers: dict[str, ThreadFetcher] = {}
    client = httpx.Client(
        timeout=20.0,
        headers={"User-Agent": config.ingest.user_agent},
        follow_redirects=True,
    )
    try:
        fetchers = {
            name: ThreadFetcher(spec, store, client, config.ingest.per_host_requests_per_second)
            for name, spec in specs.items()
        }
        for row in articles:
            spec = specs.get(row["source_name"])
            if spec is None or not threads.wants_thread(row["title"], spec):
                continue
            stats["candidates"] += 1
            item_id = threads.thread_id(row["url_raw"], spec)
            if item_id is None:
                stats["empty"] += 1
                continue
            if row["thread_id"] == item_id:
                # Appended on an earlier run; appending again would duplicate the thread.
                stats["already"] += 1
                continue
            fetcher = fetchers[row["source_name"]]
            thread = fetcher.thread(item_id)
            if not thread:
                stats["empty"] += 1
                continue
            body = threads.with_thread(row["body_text"], thread)
            store.set_article_text(
                row["article_id"], None, body, segment_text(body), row["outbound_links"]
            )
            store.set_article_thread(row["article_id"], item_id)
            stats["fetched"] += 1
    finally:
        client.close()
        stats["requests"] = sum(f.requests for f in fetchers.values())
    return stats


def ensure_fulltext(config: Config, store: Store, articles: list) -> dict:
    """Fetch full text for feeds with ``fetch_fulltext`` when the feed body is short (teaser).

    The page replaces the feed body only when the extract is a real article (longer, and not a
    few words from a landing page). Long feed bodies are not replaced; when the feed carries
    ``fetch_fulltext_max_words`` they are clipped to it, so a syndicated full text behind a
    redirector cannot be cut by a roundup separator.
    """
    feeds = {f.name: f for f in config.feeds}
    wanted = {name: f for name, f in feeds.items() if f.fetch_fulltext and f.enabled}
    targets = [
        row
        for row in articles
        if row["source_name"] in wanted
        and (
            # The text came from the feed, not the page: try to replace it with the article.
            row["text_source"] == "feed"
            and len(row["body_text"].split()) < feed_max_words(wanted[row["source_name"]])
        )
    ]
    stats: dict = {
        "attempted": 0,
        "extracted": 0,
        "clipped": 0,
        "failed": 0,
        "skipped": 0,
        "cached": 0,
        "reasons": defaultdict(int),
    }
    fetcher = Fetcher(config)
    try:
        for row in targets:
            feed = wanted[row["source_name"]]
            max_words = feed_max_words(feed)
            stats["attempted"] += 1
            digest = hashlib.sha256(row["url_raw"].encode()).hexdigest()
            was_cached = (config.run.cache_dir / "pages" / digest[:2] / f"{digest}.json").exists()
            html, reason = fetch_fulltext(row["url_raw"], config, store, fetcher)
            stats["cached"] += was_cached
            improved = None
            if html is not None:
                improved = _improve_article(row, html, config.run.max_unit_chars)
            if improved is not None:
                html, text, links = improved
                store.set_article_text(row["article_id"], html, text, segment_text(text), links)
                stats["extracted"] += 1
                continue
            if html is None and reason.startswith("transient:"):
                stats["skipped"] += 1
                continue
            if html is not None and _extract(html, row["url_raw"]).strip():
                # Real page, but no better than the feed body (e.g. a stub page). Remembered so
                # the same page is not fetched again on every run.
                store.cache_put(
                    _fulltext_key(row["url_raw"]),
                    "fulltext",
                    json.dumps({"html": html, "reason": "no_improvement"}).encode(),
                )
            stats["failed"] += 1
            stats["reasons"][reason if html is None else "no_improvement"] += 1
            clipped = _clip_feed_body(row, max_words) if feed.separator_regex else None
            if clipped is not None:
                text, links = clipped
                store.set_article_text(row["article_id"], None, text, segment_text(text), links)
                stats["clipped"] += 1
    finally:
        fetcher.close()
    return stats


def forget_pages(config: Config, store: Store, articles: list) -> dict:
    """Drop the cached fetch of every article page (store cache row + ``cache/pages`` file).

    Articles whose body already came from the page (``body_html`` set) are not fetched again by
    ``ensure_fulltext``, because the feed body they would replace it with is not stored. To
    re-extract those, delete the article rows and re-ingest (``link run --only ingest`` repairs
    the feed window) or clear ``data/linker.sqlite3``.
    """
    dropped = 0
    for row in articles:
        url = row["url_raw"]
        store.cache_delete(_fulltext_key(url))
        digest = hashlib.sha256(url.encode()).hexdigest()
        path = config.run.cache_dir / "pages" / digest[:2] / f"{digest}.json"
        if path.exists():
            path.unlink()
        dropped += 1
    return {"pages_forgotten": dropped}


def backfill_seg_text(config: Config, store: Store) -> dict:
    """Fill ``seg_text`` for rows stored before the column existed (no network, no LLM)."""
    rows = store.articles_missing_seg_text()
    for row in rows:
        store.set_article_text(
            row["article_id"],
            None,
            row["body_text"],
            segment_text(row["body_html"]),
            row["outbound_links"],
        )
    return {"backfilled": len(rows)}
