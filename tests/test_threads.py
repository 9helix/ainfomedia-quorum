"""Discussion threads: only "Ask HN:" items get their comments fetched (no network)."""

from __future__ import annotations

import json

import pytest

from linker.config import FeedComments
from linker.threads import (
    ThreadFetcher,
    plain_text,
    rank,
    thread_id,
    wants_thread,
    with_thread,
)

SPEC = FeedComments(
    include_title_regex="^Ask HN:",
    item_id_regex=r"news\.ycombinator\.com/item\?id=(\d+)",
    api_url="https://api.test/item/{id}.json",
    max_comments=5,
    max_depth=3,
    min_chars=1000,
)


class FakeStore:
    def __init__(self) -> None:
        self.cache: dict[str, bytes] = {}

    def cache_get(self, key: str) -> bytes | None:
        return self.cache.get(key)

    def cache_put(self, key: str, kind: str, payload: bytes) -> None:
        self.cache[key] = payload


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.status_code = 200
        self.content = json.dumps(payload).encode()

    def json(self) -> dict:
        return json.loads(self.content)


class FakeClient:
    def __init__(self, items: dict[int, dict]) -> None:
        self.items = items
        self.requested: list[str] = []

    def get(self, url: str) -> FakeResponse:
        self.requested.append(url)
        item_id = int(url.split("/item/")[1].split(".")[0])
        return FakeResponse(self.items[item_id])

    def close(self) -> None:
        pass


def _item(item_id: int, **kw) -> dict:
    base = {"id": item_id, "time": 1_797_000_000, "type": "comment", "score": 1}
    base.update(kw)
    return base


def _story(**kids) -> dict:
    return {"id": 1, "type": "story", "time": 1_797_000_000, "kids": kids.get("kids", [])}


def test_only_ask_hn_titles_want_a_thread():
    assert wants_thread("Ask HN: How do I stop getting dumber", SPEC)
    assert not wants_thread("Show HN: Something I built", SPEC)
    assert not wants_thread("OpenPilot 1.0", SPEC)


def test_tell_hn_items_get_no_thread():
    # A Tell HN post is the author's text; its comments are discussion, not the answer.
    assert not wants_thread("Tell HN: Canada just passed privacy-destroying Bill C-22", SPEC)


def test_thread_id_comes_from_the_item_url():
    assert thread_id("https://news.ycombinator.com/item?id=50908326", SPEC) == "50908326"
    assert thread_id("https://example.com/post", SPEC) is None


def test_thread_renders_replies_with_nesting_and_skips_empty_comments():
    items = {
        1: _story(kids=[10, 20]),
        10: _item(10, by="alice", score=9, text="First answer<p>with two paragraphs", kids=[11]),
        11: _item(11, by="bob", score=2, text="A nested reply"),
        20: _item(20, by="carol", score=4, text="   "),
    }
    fetcher = ThreadFetcher(SPEC, FakeStore(), FakeClient(items), min_interval_s=0)
    thread = fetcher.thread("1")

    assert "Comment 1 (alice, 9 points): First answer with two paragraphs" in thread
    assert "  Comment 1.1 (bob, 2 points): A nested reply" in thread
    assert "carol" not in thread


def test_dead_comments_never_reach_the_body():
    """On a real thread the top-ranked replies were all "[dead]"; the body led with them."""
    items = {
        1: _story(kids=[10, 20]),
        10: _item(10, by="yafeiml", score=0, text="[dead]"),
        20: _item(20, by="real", score=0, text="An actual answer"),
    }
    thread = ThreadFetcher(SPEC, FakeStore(), FakeClient(items), min_interval_s=0).thread("1")
    assert "[dead]" not in thread
    assert thread.startswith("Comment 1 (real")  # the dead one takes no number


def test_entities_are_unescaped_until_stable():
    """HN returns pre-escaped text, so one unescape left "&#x27;" in the body."""
    assert plain_text("That&amp;#x27;s common") == "That's common"
    assert plain_text("&quot;paste this prompt&quot;") == '"paste this prompt"'


def test_thread_is_cached_so_a_second_read_makes_no_requests():
    items = {1: _story(kids=[10]), 10: _item(10, by="alice", text="Only answer")}
    store = FakeStore()
    client = FakeClient(items)
    first = ThreadFetcher(SPEC, store, client, min_interval_s=0)
    text = first.thread("1")
    requests_after_first = len(client.requested)

    second = ThreadFetcher(SPEC, store, client, min_interval_s=0)
    assert second.thread("1") == text
    assert len(client.requested) == requests_after_first
    assert second.requests == 0


def test_requests_are_bounded_by_the_output_budget_not_the_thread_size():
    """A 300-reply question must not cost 300 requests at one per second."""
    kids = list(range(100, 400))
    items = {1: _story(kids=kids)}
    for kid in kids:
        items[kid] = _item(kid, text=f"answer {kid}")
    client = FakeClient(items)
    spec = SPEC.model_copy(update={"max_comments": 5})
    ThreadFetcher(spec, FakeStore(), client, min_interval_s=0).thread("1")
    assert len(client.requested) <= 1 + 5 * 2


def test_depth_limit_stops_descent():
    items = {
        1: _story(kids=[10]),
        10: _item(10, text="level one", kids=[11]),
        11: _item(11, text="level two", kids=[12]),
        12: _item(12, text="level three", kids=[13]),
        13: _item(13, text="level four"),
    }
    thread = ThreadFetcher(SPEC, FakeStore(), FakeClient(items), min_interval_s=0).thread("1")
    assert "level three" in thread
    assert "level four" not in thread


def test_rank_prefers_a_fresh_heavily_voted_comment():
    now = 1_797_100_000.0
    fresh = _item(10, time=int(now) - 3600, score=40)
    old = _item(11, time=int(now) - 40 * 3600, score=40)
    assert [item["id"] for item in rank([old, fresh], now)] == [10, 11]


def test_with_thread_keeps_one_plain_section():
    body = "Ask HN: Why?"
    out = with_thread(body, "Comment 1 (a, 1 points): because")
    assert out.startswith("Ask HN: Why?")
    assert out.endswith("because")
    assert with_thread(body, "   ") == body


def test_ingest_appends_the_thread_once_per_article():
    """Re-running the stage re-read the article body and appended the thread again."""
    import types

    from linker import ingest

    spec = SPEC
    config = types.SimpleNamespace(
        feeds=[types.SimpleNamespace(name="Hacker News", enabled=True, comments=spec)],
        ingest=types.SimpleNamespace(
            user_agent="test", per_host_requests_per_second=0.0, feed_read_cache_s=0
        ),
    )
    items = {1: _story(kids=[10]), 10: _item(10, by="alice", text="Only answer")}

    class Store(FakeStore):
        def __init__(self) -> None:
            super().__init__()
            self.rows = {"a1": {
                "article_id": "a1",
                "source_name": "Hacker News",
                "title": "Ask HN: Why?",
                "url_raw": "https://news.ycombinator.com/item?id=1",
                "body_text": "Why?",
                "outbound_links": "[]",
                "thread_id": None,
            }}
            self.written: list[str] = []

        def set_article_text(self, article_id, html, text, seg, links):
            self.rows[article_id]["body_text"] = text
            self.rows[article_id]["outbound_links"] = links
            self.written.append(text)

        def set_article_thread(self, article_id, tid):
            self.rows[article_id]["thread_id"] = tid

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(ingest.httpx, "Client", lambda **kw: FakeClient(items))
    store = Store()
    first = ingest.ensure_threads(config, store, list(store.rows.values()))
    second = ingest.ensure_threads(config, store, list(store.rows.values()))

    assert first["fetched"] == 1 and second["fetched"] == 0 and second["already"] == 1
    body = store.rows["a1"]["body_text"]
    assert body.count("Only answer") == 1


def test_hn_stats_footer_is_not_part_of_the_post():
    from linker.threads import strip_feed_noise

    posted = "<p>My post.</p>"
    raw = (
        posted + '<p>Comments URL: <a href="https://x">x</a></p>'
        "<p>Points: 12</p><p># Comments: 34</p>"
    )
    assert strip_feed_noise(raw) == posted


def test_hn_article_url_survives_the_footer_strip():
    """A link post's only feed text is "Article URL:", which fulltext replaces with the page."""
    from linker.threads import strip_feed_noise

    article = '<p>Article URL: <a href="https://x.test/a">https://x.test/a</a></p>'
    raw = (
        article + '<p>Comments URL: <a href="https://hn">hn</a></p>'
        "<p>Points: 1</p><p># Comments: 2</p>"
    )
    assert strip_feed_noise(raw) == article
