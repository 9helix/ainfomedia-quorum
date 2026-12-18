"""The Batch email splitter against a real email structure (tests/fixtures/batch_email.html).

Edge-triggered feeds are the ones that break silently: a wrong split yields fewer units, and a
fewer-unit run looks like a quiet news week rather than a failure. The fixture is a trimmed copy
of a real Kill the Newsletter email, and each test below pins one rule that a previous version
got wrong.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from linker.email_split import _is_story, split_newsletter

FIXTURE = Path(__file__).parent / "fixtures" / "batch_email.html"


@pytest.fixture
def email() -> str:
    return FIXTURE.read_text()


def test_stories_of_a_real_email(email: str):
    stories = split_newsletter(email)
    assert [s.headline for s in stories] == [
        "Astra Costs Less, Codes Better",
        "Data Points: The Cost Curve Bends",
    ]


def test_each_story_carries_only_its_own_text(email: str):
    stories = split_newsletter(email)
    first, second = stories
    assert "Astra Costs Less" in first.html
    assert "Data Points: The Cost Curve Bends" not in first.html
    assert "Cost Curve" in second.html
    assert "Astra Costs Less" not in second.html


def test_story_body_keeps_its_paragraphs(email: str):
    body = split_newsletter(email)[0].html
    assert body.count("<p") >= 4
    assert "Why it matters" in body


def test_non_story_modules_are_dropped(email: str):
    headlines = {s.headline for s in split_newsletter(email)}
    assert "News" not in headlines
    assert "Work With Andrew Ng" not in headlines
    assert "Learn More About AI With Data Points!" not in headlines


def test_typographic_apostrophe_is_accepted(email: str):
    """The real emails use "We’re", U+2019. Matching only "We're" drops every real story."""
    assert "We’re thinking" in email
    assert len(split_newsletter(email)) == 2
    straighter = email.replace("We’re thinking", "We're thinking")
    assert len(split_newsletter(straighter)) == 2


def test_a_labelled_section_is_required(email: str):
    """A promo with an <h1> and a marker but no What's new/Why it matters is not a story."""
    promo = email.replace(
        '<h1 style="font-size: 24px;">Learn More About AI With Data Points!</h1>',
        '<h1 style="font-size: 24px;">Become a sponsor</h1>',
    )
    assert [s.headline for s in split_newsletter(promo)] == [
        "Astra Costs Less, Codes Better",
        "Data Points: The Cost Curve Bends",
    ]


def test_marker_must_close_the_module():
    """A "We're thinking" mention near the start of a long module does not make it a story."""
    long_body = "We're thinking about this. " + ("filler sentence. " * 200)
    assert not _is_story("Some promo", "What's new: x. " + long_body)


def test_non_story_heading_is_matched_whole():
    """A heading is excluded by its full text; "Data Points: ..." is a real story."""
    marker = "What's new: x. We're thinking: y."
    assert not _is_story("News", marker)
    assert not _is_story("Data Points", marker)
    assert not _is_story("Work With Andrew Ng", marker)
    assert _is_story("Data Points: The Cost Curve Bends", marker)


def test_a_promo_email_yields_no_stories():
    promo = (
        '<div class="hs_cos_wrapper hs_cos_wrapper_type_rich_text">'
        "<h1>Help shape our AI developer conference</h1>"
        "<p>Tell us what you want to see. We're thinking about formats.</p></div>"
    )
    assert split_newsletter(promo) == []
