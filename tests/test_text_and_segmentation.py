from __future__ import annotations

import hashlib

import pytest

from linker.segment import match_separator, segment_article, split_blocks
from linker.store import Store
from linker.textutil import canonical_url, normalise_body, segment_text, truncate_words


def test_normalise_body_unescapes_double_encoded_markup():
    raw = "<p>a &amp;amp; b</p><br><br>***<br /><p>next<br/>line</p>"
    out = normalise_body(raw)
    assert "a & b" in out
    assert "***" in out.split("\n")
    assert "next\nline" in out
    assert "<" not in out


def test_normalise_body_blockquote_marker_from_quot_gt():
    assert normalise_body("&quot;&gt;Hello") == '">Hello'


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTPS://WWW.Example.COM/Path/", "https://example.com/Path"),
        ("https://example.com/a?utm_source=x&fbclid=1&id=7#frag", "https://example.com/a?id=7"),
        ("https://example.com/story/amp", "https://example.com/story"),
        ("https://example.com/story.amp.html", "https://example.com/story.html"),
        ("https://example.com/", "https://example.com"),
        ("https://example.com/a?b=2&a=1", "https://example.com/a?a=1&b=2"),
    ],
)
def test_canonical_url(raw, expected):
    assert canonical_url(raw) == expected


def test_separator_matches_normalised_body():
    body = normalise_body("<p>one</p><br /><br />***<br /><br /><p>two</p>")
    blocks, _ = split_blocks(body, r"^\s*\*{3}\s*$")
    assert blocks == ["one", "two"]


def test_separator_with_indent_under_unclosed_tag():
    assert match_separator("   ***", r"^\s*\*{3}$")
    assert match_separator("***", r"^\s*\*{3}$")
    assert not match_separator("normal text", r"^\s*\*{3}$")


def test_separator_is_a_full_line_never_a_sentence_prefix():
    # `^The Download:` must not cut a story that merely starts with that phrase.
    assert match_separator("The Download:", r"^The Download:")
    assert not match_separator("The Download: links between X and Y", r"^The Download:")
    assert not match_separator("First story", r"^First")


def test_bold_lead_in_opens_the_story_it_is_in():
    # a paragraph that opens with bold is a story start: the bold text is its title and the rest
    # is its first text (this is how Import AI and The Batch label a story's entry)
    body = segment_text("<p>Intro.</p><p><b>What’s new:</b> OpenAI shipped it.</p>")
    blocks, titles = split_blocks(body, r"^\*\*")
    assert titles == ["", "What’s new:"]
    assert blocks[1] == "OpenAI shipped it."


def test_whole_line_bold_is_a_story_title():
    # "**News**" alone is the next story's title: the marker line itself is dropped
    body = segment_text("<p>intro</p><p><b>News</b></p><p>story</p>")
    blocks, _ = split_blocks(body, r"^\*\*[^*]{1,40}\*\*$")
    assert blocks == ["intro", "story"]


def test_segment_text_marks_bold_and_heading_structure():
    html = "<h2>Head</h2><p><b>Lead:</b> text</p><p><em><strong>Speech</strong></em></p>"
    assert segment_text(html) == "## Head\n\n**Lead:** text\n\n**Speech**"


def test_segment_text_keeps_paragraphs_apart_without_closing_p():
    # unencoded newsletters use divs and styled spans: every div is a block, bold spans are bold
    html = (
        '<div><span style="font-weight: bold; color: #000000;">News</span></div>'
        "<div>First story text.</div>"
    )
    assert segment_text(html) == "**News**\n\nFirst story text."


def test_heading_separator_needs_its_own_block():
    body = segment_text(
        "<h2>Story one</h2><p><b>Lead.</b> Text one.</p>"
        "<h2>Story two</h2><p><b>Lead.</b> Text two.</p>"
    )
    assert body.startswith("## Story one")
    blocks, titles = split_blocks(body, r"^#{1,2} ")
    assert titles == ["Story one", "Story two"]
    assert blocks[0] == "**Lead.** Text one."  # the heading line is the story title
    assert blocks[1] == "**Lead.** Text two."
    # the heading text alone is not a separator: it must be a heading (level prefix present)
    assert len(split_blocks("Story one\n\nStory two", r"^#{1,2} ")[0]) == 1


def test_bold_leadin_separator_matches_only_blocks_opening_with_bold():
    body = segment_text(
        "<p><b>First story.</b> Body one.</p><p>More of one.</p>"
        "<p><b>Second story.</b> Body two.</p>"
    )
    assert body.startswith("**First story.**")
    blocks, titles = split_blocks(body, r"^\*\*")
    assert titles == ["First story.", "Second story."]
    assert blocks == ["Body one.\n\nMore of one.", "Body two."]
    # a one-word bold paragraph is not a lead-in: it is the next block's headline
    one_word = segment_text("<p><b>Story one.</b> Body one.</p><p><b>Next</b></p><p>Text.</p>")
    blocks, titles = split_blocks(one_word, r"^\*\*")
    assert titles == ["Story one.", "Next"]
    assert blocks[1] == "Text."


def test_prose_marker_matches_the_bare_marker_only():
    assert match_separator("$ The Download:", "\u00a7^\\$ The Download:$")
    assert not match_separator("The Download: links between X and Y", "\u00a7^The Download:$")


def test_a_text_pattern_does_not_take_prose_apart():
    # a pattern without the § marker keeps only a bare marker line: never a sentence prefix
    assert match_separator("The Download:", r"^The Download:")
    assert not match_separator("The Download: links between X and Y", r"^The Download:")


def test_table_cell_bold_leadin_starts_a_line():
    html = (
        "<table><tr><td><strong>Story one.</strong> Text one.</td></tr>"
        "<tr><td><strong>Story two.</strong> Text two.</td></tr></table>"
    )
    body = segment_text(html)
    assert [line for line in body.split("\n") if line.startswith("**Story")] == [
        "**Story one.** Text one.",
        "**Story two.** Text two.",
    ]


def test_segment_text_keeps_prose_of_normalise_body():
    html = "<div><h2>Head</h2><p>Para <strong>bold</strong> text.</p><ul><li>item</li></ul></div>"
    expected = "## Head\n\nPara **bold** text.\n\nitem"  # headings keep "##", bold gets "**"
    assert segment_text(html) == expected
    assert normalise_body(segment_text(html)) == expected  # only the block breaks are added


def test_truncate_words_never_cuts_inside_a_word():
    assert truncate_words("one two three four", 2) == "one two"
    assert truncate_words("one two", 0) == "one two"


def _article(body: str, title: str = "t") -> dict:
    return {
        "article_id": hashlib.sha1(title.encode()).hexdigest()[:16],
        "source_name": "Feed",
        "title": title,
        "body_text": body,
    }


def test_segment_article_prefers_seg_text():
    article = _article("plain body") | {
        "seg_text": "First headline\nbody one\n\n***\n\nSecond headline\nbody two"
    }
    units, _ = segment_article(article, r"^\*{3}$", 6000)
    assert [u["title"] for u in units] == ["First headline", "Second headline"]


def test_no_separator_yields_exactly_one_unit():
    units, reason = segment_article(_article("a" * 100), None, 6000)
    assert len(units) == 1
    assert units[0]["block_index"] == 0
    assert reason is None


def test_separator_yields_many_units():
    body = "First headline\nbody one\n***\nSecond headline\nbody two"
    units, reason = segment_article(_article(body), r"^\s*\*{3}\s*$", 6000)
    assert [u["title"] for u in units] == ["First headline", "Second headline"]
    assert len({u["unit_id"] for u in units}) == 2
    assert reason is None


def test_separator_miss_oversized_is_segmentation_failed():
    units, reason = segment_article(_article("x " * 100), r"^\s*\*{3}\s*$", 50)
    assert reason == "segmentation_failed"
    assert units[0]["segmentation_failed"] is True


def test_empty_body_is_a_failed_unit_not_an_exception():
    for separator in (None, r"^\s*\*{3}\s*$"):
        units, reason = segment_article(_article("   "), separator, 6000)
        assert reason == "empty_body"
        assert units[0]["segmentation_failed"] is True


def test_separator_miss_at_edges_is_not_failure():
    body = "***\nshort story text"
    _, reason = segment_article(_article(body), r"^\s*\*{3}\s*$", 10)
    assert reason is None


def test_run_segment_recuts_when_stored_body_changed(tmp_path):
    """A full-text replacement must invalidate existing units even at the same block count."""
    from linker.config import Config
    from linker.segment import run_segment

    config = Config.model_validate(
        {
            "run": {"llm_model": "test/model"},
            "feeds": [{"name": "Feed", "url": "https://feed.test/rss", "separator_regex": None}],
        }
    )
    config.run.db_path = tmp_path / "db.sqlite3"
    config.run.cache_dir = tmp_path / "cache"
    store = Store(config.run.db_path)
    store.insert_article(
        {
            "article_id": "a1",
            "source_name": "Feed",
            "guid": "g1",
            "url_raw": "https://x.test/a",
            "url_canonical": "https://x.test/a",
            "title": "t",
            "published_at": "2026-01-01T00:00:00+00:00",
            "body_html": "<p>x</p>",
            "body_text": "feed teaser " * 100,
            "outbound_links": "[]",
            "duplicate_of": None,
            "first_seen_at": "2026-01-01T00:00:00+00:00",
        }
    )
    store.conn.commit()
    assert run_segment(config, store)["resegmented"] == 1
    assert run_segment(config, store)["resegmented"] == 0  # unchanged: nothing to do
    store.set_article_text("a1", "<p>y</p>", "page text " * 100, "page text " * 100, "[]")
    assert run_segment(config, store)["resegmented"] == 1
    assert store.units()[0]["text"].startswith("page text")
    store.close()


def test_store_dedup_helpers(tmp_path):
    store = Store(tmp_path / "db.sqlite3")
    row = {
        "article_id": "a1",
        "source_name": "Feed",
        "guid": "g1",
        "url_raw": "https://x.test/a?utm_source=1",
        "url_canonical": "https://x.test/a",
        "title": "t",
        "published_at": "2026-01-01T00:00:00+00:00",
        "body_html": "<p>x</p>",
        "body_text": "x",
        "outbound_links": "[]",
        "duplicate_of": None,
        "first_seen_at": "2026-01-01T00:00:00+00:00",
    }
    store.insert_article(row)
    store.conn.commit()
    assert store.article_exists("Feed", "g1")
    assert store.canonical_url_seen("https://x.test/a")
    store.close()


def test_articles_below_min_words_are_dropped(tmp_path):
    from linker.config import Config
    from linker.segment import run_segment

    config = Config.model_validate(
        {
            "run": {"llm_model": "test/model"},
            "ingest": {"min_article_words": 20},
            "feeds": [{"name": "Feed", "url": "https://feed.test/rss"}],
        }
    )
    config.run.db_path = tmp_path / "db.sqlite3"
    config.run.cache_dir = tmp_path / "cache"
    store = Store(config.run.db_path)
    for i, body in enumerate(("short body only", " ".join(["word"] * 30))):
        store.insert_article(
            {
                "article_id": f"a{i}",
                "source_name": "Feed",
                "guid": f"g{i}",
                "url_raw": f"https://x.test/{i}",
                "url_canonical": f"https://x.test/{i}",
                "title": "t",
                "published_at": "2026-01-01T00:00:00+00:00",
                "body_html": "",
                "body_text": body,
                "seg_text": body,
                "outbound_links": "[]",
                "duplicate_of": None,
                "first_seen_at": "2026-01-01T00:00:00+00:00",
            }
        )
    store.conn.commit()
    stats = run_segment(config, store)
    assert stats["exclusions"] == {"too_short": 1}
    assert {u["article_id"] for u in store.units()} == {"a1"}
    assert any(r["reason"] == "too_short" for r in store.skips())
    store.close()


def test_per_feed_min_article_words_overrides_the_global_floor(tmp_path):
    """A breach feed's 80-word notices survive a global 200-word floor."""
    from linker.config import Config
    from linker.segment import run_segment

    config = Config.model_validate(
        {
            "run": {"llm_model": "test/model"},
            "ingest": {"min_article_words": 200},
            "feeds": [{"name": "Breaches", "url": "https://b.test/rss", "min_article_words": 40}],
        }
    )
    config.run.db_path = tmp_path / "db.sqlite3"
    config.run.cache_dir = tmp_path / "cache"
    store = Store(config.run.db_path)
    store.insert_article(
        {"article_id": "a1", "source_name": "Breaches", "guid": "g1",
         "url_raw": "https://b.test/1", "url_canonical": "https://b.test/1", "title": "t",
         "published_at": "2026-01-01T00:00:00+00:00", "body_html": "",
         "body_text": " ".join(["word"] * 80), "seg_text": " ".join(["word"] * 80),
         "outbound_links": "[]", "duplicate_of": None,
         "first_seen_at": "2026-01-01T00:00:00+00:00"}
    )
    store.conn.commit()
    stats = run_segment(config, store)
    assert "too_short" not in stats["exclusions"]
    assert {u["article_id"] for u in store.units()} == {"a1"}
    store.close()


def test_units_of_a_provisionally_skipped_article_are_not_returned(tmp_path):
    """A title rule that starts matching later must remove the article's units from the run."""
    store = Store(tmp_path / "db.sqlite3")
    row = {
        "article_id": "a1", "source_name": "Feed", "guid": "g1",
        "url_raw": "https://x.test/1", "url_canonical": "https://x.test/1",
        "title": "Local AI Weekly #12", "published_at": "2026-01-01T00:00:00+00:00",
        "body_html": "", "body_text": "body " * 50, "seg_text": "body " * 50,
        "outbound_links": "[]", "duplicate_of": None,
        "first_seen_at": "2026-01-01T00:00:00+00:00",
    }
    store.insert_article(row)
    store.conn.commit()
    store.replace_units("a1", [{"unit_id": "u1", "article_id": "a1", "block_index": 0,
                                "title": "t", "text": "body", "segmentation_failed": False}])
    assert [u["unit_id"] for u in store.units()] == ["u1"]
    store.set_provisional("a1", True)
    assert store.units() == []          # skipped article contributes no units
    store.set_provisional("a1", False)
    assert [u["unit_id"] for u in store.units()] == ["u1"]  # restored on rule change
    store.close()
