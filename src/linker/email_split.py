"""Split an email-style feed entry into per-story feed entries.

Implemented for one sender: a DeepLearning.AI newsletter delivered through Kill the Newsletter.
The rule below depends on the email builder that produces it (HubSpot's
``hs_cos_wrapper_type_rich_text`` modules and the authors' "We're thinking:" closing paragraph),
so a second newsletter would need its own split rule, not this one parameterised.

Some feeds publish a whole email as one entry (Kill the Newsletter turns a The Batch issue into a
single Atom entry holding every story). One entry means one unit, and no separator regex can
recover the stories: the email nests them in modules, and its "News" heading, sponsor blocks and
job ads look like section marks.

A feed opts in with ``newsletter: true``; this module then rewrites each entry into one entry per
story before ingest sees it. The rule is the newsletter's own: a story is a rich-text module whose
``<h1>`` is followed by the authors' "We're thinking:" paragraph that closes it. The headline
becomes the entry title, the module body the content. The Batch's "News", "Data Points" and
"Work With Andrew Ng" headings and its conference promos do not end that way, so they never
become articles.

Parsing is ``html.parser`` only (no extra dependency): the collector tracks ``<div>`` depth to
find a module, keeps the raw tag markup of everything inside it, and records the ``<h1>`` text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

STORY_MARKER = "we're thinking"
# Section labels that reuse the layout but are not stories.
_NON_STORY_HEADINGS = {"news", "data points", "work with andrew ng", "sponsor", "sponsors"}
# The labelled sections every Batch story carries.
_STORY_SECTION = re.compile(
    r"(what's new|how it works|performance|why it matters|behind the news):", re.IGNORECASE
)
_RICH_TEXT_CLASS = "hs_cos_wrapper_type_rich_text"


def norm_text(text: str) -> str:
    """Unify typographic punctuation so "We’re" and "We're" match, and collapse whitespace."""
    for src, dst in (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u00a0", " "),
        ("\u201c", '"'),
        ("\u201d", '"'),
    ):
        text = text.replace(src, dst)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class _Module:
    heading: str = ""
    html: list[str] = field(default_factory=list)


class _ModuleParser(HTMLParser):
    """Collect ``hs_cos_wrapper_type_rich_text`` modules as raw HTML, with their ``<h1>`` text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.modules: list[_Module] = []
        self._module: _Module | None = None
        self._module_open_divs = 0  # unmatched <div>s inside the current module
        self._in_h1 = False
        self._h1: list[str] = []

    def _render(self, tag: str, attrs) -> str:
        parts = " ".join(f'{k}="{v}"' if v is not None else k for k, v in attrs)
        return f"<{tag} {parts}>" if parts else f"<{tag}>"

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if self._module is None:
            if tag == "div" and _RICH_TEXT_CLASS in (attr.get("class") or "").split():
                self._module = _Module()
                self.modules.append(self._module)
                self._module_open_divs = 0
            return
        if tag == "div":
            self._module_open_divs += 1
        if tag == "h1":
            self._in_h1 = True
            self._h1 = []
        self._module.html.append(self._render(tag, attrs))

    def handle_startendtag(self, tag, attrs):
        if self._module is not None:
            rendered = self._render(tag, attrs)
            self._module.html.append(rendered[:-1] + "/>")

    def handle_endtag(self, tag):
        if self._module is None:
            return
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            self._module.heading = norm_text("".join(self._h1))
        if tag == "div":
            if self._module_open_divs == 0:
                self._module = None  # the wrapper itself closes: module complete
                return
            self._module_open_divs -= 1
        self._module.html.append(f"</{tag}>")

    def handle_data(self, data):
        if self._module is None:
            return
        if self._in_h1:
            self._h1.append(data)
        self._module.html.append(data)


@dataclass
class Story:
    headline: str
    html: str


def split_newsletter(html: str) -> list[Story]:
    """The stories of one email entry, in document order (empty for a promo email)."""
    parser = _ModuleParser()
    parser.feed(html)
    parser.close()
    stories: list[Story] = []
    for module in parser.modules:
        body = "".join(module.html)
        text = norm_text(re.sub(r"<[^>]+>", " ", body))
        if _is_story(module.heading, text):
            stories.append(Story(headline=module.heading, html=body))
    return stories


def _is_story(heading: str, text: str) -> bool:
    if not heading or heading.strip().lower() in _NON_STORY_HEADINGS:
        return False
    if not _STORY_SECTION.search(text):
        return False
    # The opinion paragraph closes every real story; a mention elsewhere (a promo quoting it)
    # does not count.
    return STORY_MARKER in text.lower()[-600:]
