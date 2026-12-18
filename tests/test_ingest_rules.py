"""Ingest rules: segmentation text and the clip for long bodies behind a redirector (no network)."""

from __future__ import annotations

from datetime import UTC, datetime

from linker.config import Feed
from linker.ingest import _article_row


def _feed(**kw) -> Feed:
    return Feed(name="Feed", url="https://feed.test/rss", **kw)


def _published() -> datetime:
    return datetime(2026, 12, 1, 10, 0, tzinfo=UTC)


def _entry(body: str, n: int = 1) -> dict:
    return {
        "id": f"guid-{n}",
        "title": "Story",
        "link": f"https://feed.test/story-{n}",
        "summary": body,
    }


def test_article_row_stores_segmentation_text():
    row = _article_row(
        _feed(), _entry("<p>Story one.</p><h2>Section</h2>"), "Story", "guid-1", _published(), None
    )
    assert row["body_text"] == "Story one.\n\nSection"
    assert row["seg_text"] == "Story one.\n\n## Section"


def test_long_body_from_a_separator_feed_is_not_clipped_to_the_teaser_size():
    """The teaser threshold decides whether to fetch; it must not cap a stored feed body.

    Clipping every article of a feed with a separator stored Latent Space and MIT Technology
    Review pieces at ~150 words, which ingest.min_article_words then dropped as too_short.
    """
    entry = _entry("<p>" + ("word " * 400) + "</p>")
    feed = _feed(separator_regex=r"^#{1,2} ", fetch_fulltext_max_words=150)
    row = _article_row(feed, entry, "Story", "guid-1", _published(), None)
    assert len(row["body_text"].split()) == 400


def _store(tmp_path):
    from linker.store import Store

    store = Store(tmp_path / "db.sqlite3")
    row = {
        "article_id": "a1",
        "source_name": "Feed",
        "guid": "g1",
        "url_raw": "https://x.test/a",
        "url_canonical": "https://x.test/a",
        "title": "t",
        "published_at": "2026-01-01T00:00:00+00:00",
        "body_html": "<p>teaser</p>",
        "body_text": "feed teaser",
        "seg_text": "feed teaser",
        "text_source": "feed",
        "outbound_links": "[]",
        "duplicate_of": None,
        "first_seen_at": "2026-01-01T00:00:00+00:00",
    }
    store.insert_article(row)
    store.conn.commit()
    return store


def _config(tmp_path, monkeypatch):
    from linker.config import Config

    config = Config.model_validate(
        {
            "run": {"llm_model": "test/model", "cache_dir": str(tmp_path / "cache")},
            "feeds": [{"name": "Feed", "url": "https://feed.test/rss"}],
        }
    )
    return config


def _page(word: str = "word") -> str:
    """A full document, as the fetcher returns: a bare fragment extracts to nothing."""
    return "<html><body><article><p>" + (f"{word} " * 600) + "</p></article></body></html>"


def test_teaser_from_feed_is_a_fetch_target(tmp_path, monkeypatch):
    """body_html is set by ingest too, so it can never mean 'already extracted'."""
    from linker import ingest

    store = _store(tmp_path)
    fetched = []

    def fake_page(self, url):
        fetched.append(url)
        return _page(), "ok"

    monkeypatch.setattr(ingest.Fetcher, "page_for", fake_page)
    stats = ingest.ensure_fulltext(_config(tmp_path, monkeypatch), store, store.articles())
    assert stats["attempted"] == 1
    assert fetched == ["https://x.test/a"]
    assert store.articles()[0]["text_source"] == "page"
    store.close()


def test_article_already_from_page_is_not_fetched_again(tmp_path, monkeypatch):
    from linker import ingest

    store = _store(tmp_path)
    store.set_article_text("a1", "<p>page</p>", "page text", "page text", "[]")
    fetched = []
    monkeypatch.setattr(ingest.Fetcher, "page_for", lambda self, url: fetched.append(url))
    stats = ingest.ensure_fulltext(_config(tmp_path, monkeypatch), store, store.articles())
    assert stats["attempted"] == 0
    assert fetched == []
    store.close()


def test_entries_older_than_max_age_days_are_not_stored(tmp_path, monkeypatch):
    from linker import ingest

    store = _store(tmp_path)
    config = _config(tmp_path, monkeypatch)
    config.ingest.max_age_days = 3
    now = ingest.utcnow()

    class Response:
        status_code = 200
        headers = {"content-type": "application/rss+xml"}  # noqa: RUF012 - test stand-in
        content = (
            '<?xml version="1.0"?><rss version="2.0"><channel><title>F</title>'
            f"<item><guid>old</guid><title>Old</title><link>https://feed.test/old</link>"
            f"<pubDate>{now.replace(year=2020).strftime('%a, %d %b %Y %H:%M:%S +0000')}</pubDate>"
            "<description>x</description></item>"
            f"<item><guid>new</guid><title>New</title><link>https://feed.test/new</link>"
            f"<pubDate>{now.strftime('%a, %d %b %Y %H:%M:%S +0000')}</pubDate>"
            "<description>x</description></item>"
            "</channel></rss>"
        ).encode()

    monkeypatch.setattr(ingest.Fetcher, "robots_allowed", lambda self, url: True)
    monkeypatch.setattr(ingest.Fetcher, "get", lambda self, url, headers=None: Response())
    summary = ingest.grab_feed(config.feeds[0], config, store, ingest.Fetcher(config))
    assert summary["new"] == 1
    assert summary["stale_older"] == 1
    assert "old" not in {r["guid"] for r in store.articles()}
    assert "new" in {r["guid"] for r in store.articles()}


def test_newsletter_splits_stories_and_drops_promos():
    from linker.email_split import split_newsletter

    story = (
        '<div class="hs_cos_wrapper_type_rich_text"><h1>Story&#160;One</h1>'
        "<p>What’s new: a model.</p><p>Why it matters: things.</p>"
        "<p>We’re thinking: it is fine.</p><div><p>nested</p></div></div>"
    )
    promo = (
        '<div class="hs_cos_wrapper_type_rich_text"><h1>Work With Andrew Ng</h1>'
        "<p>Apply now.</p></div>"
    )
    label = '<div class="hs_cos_wrapper_type_rich_text"><h1>News</h1></div>'
    stories = split_newsletter(f"<div>{promo}{label}{story}</div>")
    assert [s.headline for s in stories] == ["Story One"]  # curly apostrophe, nbsp entity
    assert "nested" in stories[0].html  # nested divs stay inside the story


def test_newsletter_specs_promote_each_story_with_a_stable_id(tmp_path):
    from linker import ingest

    store = _store(tmp_path)
    entry = {
        "id": "urn:ktn:abc",
        "link": "https://ktn.test/entries/abc.html",
        "title": "Issue subject",
        "published": "2026-12-04T10:00:00Z",
        "content": [
            {
                "value": '<div class="hs_cos_wrapper_type_rich_text"><h1>First</h1>'
                "<p>What’s new: x.</p><p>We’re thinking: y.</p></div>"
                '<div class="hs_cos_wrapper_type_rich_text"><h1>Second</h1>'
                "<p>How it works: x.</p><p>We’re thinking: y.</p></div>"
            }
        ],
    }
    specs, promoted = ingest.newsletter_specs("Feed", [entry], store)
    assert promoted == 2
    assert [s["id"] for s in specs] == ["urn:ktn:abc:story-1", "urn:ktn:abc:story-2"]
    assert [s["title"] for s in specs] == ["First", "Second"]
    assert specs[0]["link"] == "https://ktn.test/entries/abc/story-1.html"
    store.close()


def test_story_links_canonicalise_apart_so_ingest_keeps_every_story():
    """Fragment-only story links collapse to one canonical URL and lose all but the first story."""
    from linker.ingest import story_url
    from linker.textutil import canonical_url

    email = "https://kill-the-newsletter.com/feeds/x/entries/abc.html"
    links = [story_url(email, n) for n in (1, 2, 3, 4)]
    canon = [canonical_url(link) for link in links]
    assert len(set(canon)) == 4
    # The old fragment form is what broke: all four canonicalise to the email itself.
    fragments = [canonical_url(f"{email}#story-{n}") for n in (1, 2, 3, 4)]
    assert len(set(fragments)) == 1


def test_empty_body_is_kept_when_the_feed_fetches_pages(tmp_path, monkeypatch):
    """Hugging Face ships every entry with no body; the page fetch is the only source of text."""
    from linker import ingest

    config = _config(tmp_path, monkeypatch)
    config.feeds[0] = config.feeds[0].model_copy(update={"fetch_fulltext": True})
    store = _store(tmp_path)
    now = ingest.utcnow()

    class Response:
        status_code = 200
        headers = {"content-type": "application/rss+xml"}  # noqa: RUF012 - test stand-in
        content = (
            '<?xml version="1.0"?><rss version="2.0"><channel><title>F</title>'
            "<item><guid>e1</guid><title>No body</title><link>https://feed.test/e1</link>"
            f"<pubDate>{now.strftime('%a, %d %b %Y %H:%M:%S +0000')}</pubDate></item>"
            "</channel></rss>"
        ).encode()

    monkeypatch.setattr(ingest.Fetcher, "robots_allowed", lambda self, url: True)
    monkeypatch.setattr(ingest.Fetcher, "get", lambda self, url, headers=None: Response())
    summary = ingest.grab_feed(config.feeds[0], config, store, ingest.Fetcher(config))
    assert summary["empty_body"] == 0
    assert "e1" in {r["guid"] for r in store.articles()}

    store.close()

    # A fresh store: without fetch_fulltext nothing could ever produce text, so it is dropped.
    config.feeds[0] = config.feeds[0].model_copy(update={"fetch_fulltext": False})
    other = _store(tmp_path / "second")
    summary = ingest.grab_feed(config.feeds[0], config, other, ingest.Fetcher(config))
    assert summary["empty_body"] == 1
    assert "e1" not in {r["guid"] for r in other.articles()}
    other.close()


def test_robots_is_read_from_the_apex_and_a_feed_host_challenge_is_not_a_deny(tmp_path, monkeypatch):
    """robots.txt belongs to the site, so a subdomain feed asks the apex host, once."""
    from linker import ingest

    store = _store(tmp_path)
    config = _config(tmp_path, monkeypatch)
    config.run.cache_dir = tmp_path / "robots-cache"  # fresh: no cached robots from earlier tests
    config.feeds[0] = config.feeds[0].model_copy(update={"url": "https://feed.example.net/news"})
    seen = []

    class Response:
        def __init__(self, status, text, ctype="text/plain"):
            self.status_code = status
            self.text = text
            self.headers = {"content-type": ctype}

    class Client:
        def get(self, url, headers=None):
            seen.append(url)
            # Only the apex is ever asked; a subdomain request would be a bug.
            return Response(200, "User-agent: *\nDisallow: /outgoing/\n")

        def close(self):
            pass

    fetcher = ingest.Fetcher(config)
    fetcher.client = Client()
    assert fetcher.robots_allowed("https://feed.example.net/news") is True
    assert seen == ["https://example.net/robots.txt"]  # one request, apex only
    assert seen[0] == "https://example.net/robots.txt"  # apex first
    fetcher.close()
    store.close()


def test_apex_host_strips_subdomains_only():
    from linker.ingest import _apex_host

    assert _apex_host("feed.alternativeto.net") == "alternativeto.net"
    assert _apex_host("alternativeto.net") == "alternativeto.net"
    assert _apex_host("localhost:8000") == "localhost"
