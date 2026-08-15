"""Text cleaning for the job corpus.

This module fixes a concrete defect in the previous pipeline. The corpus stores
descriptions as *doubly-escaped HTML*: the raw field contains `&lt;br&gt;`,
`&lt;/li&gt;`, `&amp;nbsp;` and so on. Those were previously embedded verbatim
and injected verbatim into prompts, which meant:

* the embedding model spent a large fraction of its 256-word-piece input budget
  on markup tokens rather than on the posting's content;
* the LLM was shown text like `&lt;li&gt;5 years Python&lt;/li&gt;`;
* chunk boundaries fell inside markup instead of at semantic breaks.

Cleaning is also a security boundary. Job postings are third-party content
(see docs/security.md); this is where markup that could be mistaken for prompt
structure is removed, before the text reaches an index or a prompt.
"""

from __future__ import annotations

import html
import re
import unicodedata

#: Block-level tags whose removal should leave a line break behind, so that list
#: items and paragraphs do not run together into one unreadable sentence.
_BLOCK_TAG_RE = re.compile(
    r"</?\s*(br|p|div|li|ul|ol|tr|td|th|table|h[1-6]|hr|section|article)\b[^>]*>",
    re.IGNORECASE,
)
_ANY_TAG_RE = re.compile(r"<[^>]{0,400}?>")
_SCRIPT_STYLE_RE = re.compile(
    r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>", re.IGNORECASE | re.DOTALL
)

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+(?=\n)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
#: Zero-width and other invisible formatting characters. These are a real
#: injection vector: invisible text can carry instructions a reviewer cannot see.
_INVISIBLE_RE = re.compile(r"[​-‏  ‪-‮﻿⁠]")

_BULLET_RE = re.compile(r"^\s*[•·▪◦*-]\s*", re.MULTILINE)


def strip_html(text: str) -> str:
    """Remove markup, preserving block structure as newlines."""
    if not text:
        return ""
    without_scripts = _SCRIPT_STYLE_RE.sub(" ", text)
    with_breaks = _BLOCK_TAG_RE.sub("\n", without_scripts)
    return _ANY_TAG_RE.sub(" ", with_breaks)


def clean_description(raw: str | None, *, max_unescape_rounds: int = 3) -> str:
    """Turn a raw corpus description into clean, embeddable text.

    HTML entities are unescaped repeatedly because this corpus is doubly
    escaped: one pass turns `&amp;lt;br&amp;gt;` into `&lt;br&gt;`, and a second
    turns that into `<br>`. The round cap prevents an adversarial input from
    driving unbounded work, and the loop exits as soon as a pass changes
    nothing.
    """
    if not raw:
        return ""

    text = str(raw)
    for _ in range(max_unescape_rounds):
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped

    text = strip_html(text)
    # Unescape once more: stripping tags can reveal entities that were nested
    # inside attribute values.
    text = html.unescape(text)

    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _BULLET_RE.sub("- ", text)
    text = _TRAILING_SPACE_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_field(raw: object) -> str:
    """Clean a short scalar field (title, company, location).

    Also normalises pandas' NaN, which reads as the literal string "nan" if it
    reaches a prompt -- a small bug that is very visible to a user.
    """
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "-"}:
        return ""
    cleaned = clean_description(text)
    return " ".join(cleaned.split())


def looks_like_boilerplate(text: str, *, min_chars: int) -> bool:
    """Whether a cleaned description carries no real content.

    Short descriptions in this corpus are almost always scraping failures
    ("Apply on the company website", "See description below"). Indexing them
    adds noise to every search and gives the generator nothing to ground on.
    """
    if len(text) < min_chars:
        return True
    # A "description" that is mostly one repeated token is also an artefact.
    tokens = text.lower().split()
    if len(tokens) < 30:
        return True
    return len(set(tokens)) / len(tokens) < 0.25
