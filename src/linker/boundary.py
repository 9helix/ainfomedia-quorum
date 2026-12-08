"""Story boundaries in a normalised body.

Separators are matched against ``textutil.segment_text``, where a heading line starts with its
level (``## Story``), a paragraph that opens with bold starts with ``**``, and every paragraph
is its own line. A separator must be a **marker**, never a prefix of prose, and each kind ends
where the story does:

=========================  ===========================================================
``***``  (a stars line)    the line is dropped; the next line starts the next story
``## Story``               the heading text is the next story's title
``**News**`` (whole-line)  same: a bold paragraph by itself is the next story's title
``**Lead:** body``         the bold text is the title, the rest is the story's first text
``§^The Download:$``       the matched line's text is the title; a bare marker, matched only
                           when the rest of the line is empty
``¶^—[A-Z]``               the matched line **ends** the previous story (a byline)
=========================  ===========================================================

A line of text can only be a boundary through the bold forms. Anything else (a pager number,
a stray word) has to be a whole-line marker, which is why ``^The Download:`` never cuts
``The Download: links between…``.
"""

from __future__ import annotations

import re

PROSE_MARKER = "\u00a7"  # §: match the separator text as a literal marker, not as a regex hint
CLOSER_MARKER = "\u00b6"  # ¶: the matched line closes the previous story
BOLD = "**"


def _kind(separator_regex: str) -> tuple[str, str]:
    """``(prefix_kind, pattern_body)`` with the § or ¶ prefix removed."""
    for kind, prefix in (("prose", PROSE_MARKER), ("closer", CLOSER_MARKER)):
        if separator_regex[: len(prefix)] == prefix:
            return kind, separator_regex[len(prefix) :]
    return "", separator_regex


def _token(separator_regex: str) -> str:
    """The leading literal of the pattern: escaped, anchor and ``$`` removed (``^\\*\\*`` → ``**``)."""
    _, body = _kind(separator_regex)
    token = body[1:] if body[:1] == "^" else body
    return token.replace("\\", "").rstrip("$")


def is_whole_line(separator_regex: str) -> bool:
    """``## Story``, ``^**News**$``: the line names a section and nothing after it is prose."""
    _, body = _kind(separator_regex)
    anchored = body[:1] == "^" and body[-1:] == "$"
    heading = _token(separator_regex)[:1] == "#"
    whole_bold = _token(separator_regex).startswith(BOLD * 2)
    return anchored or heading or whole_bold


def _bold_lead_in(line: str, start: int) -> tuple[int, str] | None:
    """``(end_of_bold, text)`` for a line that opens with a bold run, else None."""
    opened_at = start
    while opened_at < len(line) and line[opened_at] == "*":
        opened_at += 1
    closed_at = line.find(BOLD, max(opened_at, start + 1))
    if closed_at > opened_at:
        return closed_at + len(BOLD), line[opened_at:closed_at]
    return None


def compile_separator(separator_regex: str) -> re.Pattern[str]:
    _, body = _kind(separator_regex)
    return re.compile(body, re.MULTILINE)


def separator_decision(line: str, separator_regex: str) -> tuple[bool, int, str]:
    """``(matched, cut_at, headline)``: where the block after a boundary starts on this line.

    ``cut_at`` is the index the block starts at. A closer cuts before its own marker, so the
    matched text stays with the story it ends.
    """
    kind, _ = _kind(separator_regex)
    pattern = compile_separator(separator_regex)
    found = pattern.match(line)
    if found is None and pattern.pattern[:1] == "^":
        found = pattern.match(line.lstrip())  # indentation lost under an unclosed tag
    if found is None:
        return False, 0, ""

    start = found.end()
    rest = line[start:].strip()
    if not rest:
        return True, len(line), line.strip()  # "***", "##" alone: mark the line, keep no text
    if kind == "closer":
        return True, len(line) - len(line.lstrip()), ""  # "—Author": close the previous story
    bold = _token(separator_regex)[:1] == "*"
    if bold and line[:start].strip(" \t*"):
        return False, 0, ""  # a bold phrase inside a paragraph is not a boundary
    if kind == "prose":
        return True, start, rest  # "§^The Download:$": the line's text is the title
    if is_whole_line(separator_regex):
        return True, len(line), rest  # "## Story", "**News**": the whole line is the title
    if not bold:
        return False, 0, ""  # only a marker line can end here
    lead = _bold_lead_in(line, start)
    if lead is None:
        # an unbalanced bold run ("**Inside the Event Horizon: …<br />") ends at its sentence
        sentence = re.split(r"(?<=[.:!?])\s", line[start:], maxsplit=1)[0]
        if len(sentence.split()) <= 25:
            return True, start + len(sentence), sentence.strip()
        return False, 0, ""
    end, text = lead
    return True, end, text
