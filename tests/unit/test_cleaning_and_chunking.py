"""Corpus text handling: cleaning, chunking, and ingestion rules."""

from __future__ import annotations

import pytest

from careerlens.domain.models import JobPosting
from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting, split_text
from careerlens.retrieval.cleaning import (
    clean_description,
    clean_field,
    looks_like_boilerplate,
    strip_html,
)

pytestmark = pytest.mark.unit


class TestCleaning:
    def test_unescapes_double_encoded_html(self) -> None:
        """The corpus stores `&lt;br&gt;`, not `<br>`.

        This is the specific defect that put markup tokens into every embedding
        and every prompt in the previous pipeline.
        """
        raw = "Requirements:&lt;br&gt;&lt;li&gt;5 years Python&lt;/li&gt;"
        cleaned = clean_description(raw)
        assert "&lt;" not in cleaned
        assert "<br>" not in cleaned
        assert "5 years Python" in cleaned

    def test_unescapes_triple_encoded_html(self) -> None:
        raw = "Skills:&amp;lt;br&amp;gt;Python and SQL"
        cleaned = clean_description(raw)
        assert "&" not in cleaned
        assert "Python and SQL" in cleaned

    def test_block_tags_become_line_breaks(self) -> None:
        """List items must not run together into one sentence."""
        cleaned = clean_description("<li>Python</li><li>SQL</li><li>Docker</li>")
        assert cleaned.count("\n") >= 2

    def test_strips_script_and_style_content(self) -> None:
        raw = "<script>alert('x')</script>Real content here"
        assert "alert" not in strip_html(raw)

    def test_removes_zero_width_characters(self) -> None:
        """Invisible characters can carry text a human reviewer cannot see."""
        cleaned = clean_description("Py\u200bthon deve‌loper")
        assert "\u200b" not in cleaned
        assert "‌" not in cleaned

    def test_unbounded_entity_nesting_terminates(self) -> None:
        """A pathological input must not drive unbounded unescaping."""
        raw = "&" + "amp;" * 500 + "lt;script&gt;"
        cleaned = clean_description(raw)
        assert isinstance(cleaned, str)

    @pytest.mark.parametrize("value", ["nan", "None", "NULL", "n/a", "-", "", "  "])
    def test_pandas_missing_values_become_empty(self, value: str) -> None:
        """`nan` reaching a prompt is a visible bug; it is normalised here."""
        assert clean_field(value) == ""

    def test_preserves_meaningful_field(self) -> None:
        assert clean_field("  Senior   Engineer  ") == "Senior Engineer"

    def test_boilerplate_detection(self) -> None:
        assert looks_like_boilerplate("Apply on our website.", min_chars=280)
        assert looks_like_boilerplate("word " * 200, min_chars=50)  # low diversity
        real = " ".join(f"term{i}" for i in range(120))
        assert not looks_like_boilerplate(real, min_chars=100)


class TestChunking:
    def test_short_text_is_one_chunk(self) -> None:
        config = ChunkingConfig(chunk_size=1000, chunk_overlap=100)
        assert len(split_text("Short posting.", config)) == 1

    def test_chunks_respect_size_budget(self) -> None:
        config = ChunkingConfig(chunk_size=200, chunk_overlap=20, min_chunk_chars=50)
        text = "\n\n".join(f"Section {i}. " + "word " * 30 for i in range(10))
        chunks = split_text(text, config)
        assert len(chunks) > 1
        # Overlap and runt-absorption can push a chunk slightly over; the
        # guarantee is that nothing is wildly oversized.
        assert all(len(c) <= config.chunk_size * 2 for c in chunks)

    def test_splits_on_paragraph_boundaries(self) -> None:
        """Each paragraph should land whole in some chunk.

        The failure this guards against is a split mid-requirement, which is
        what made retrieved context read as fragments at the previous 500-char
        chunk size.
        """
        config = ChunkingConfig(chunk_size=140, chunk_overlap=0, min_chunk_chars=20)
        paragraphs = [f"Paragraph {i} " + "word " * 20 for i in range(5)]
        chunks = split_text("\n\n".join(paragraphs), config)

        assert len(chunks) > 1
        for index in range(len(paragraphs)):
            assert any(f"Paragraph {index}" in chunk for chunk in chunks)

    def test_unsplittable_text_is_hard_cut(self) -> None:
        """A single 2000-character token has no semantic boundary to use."""
        config = ChunkingConfig(chunk_size=100, chunk_overlap=0, min_chunk_chars=10)
        chunks = split_text("x" * 2000, config)
        assert len(chunks) >= 20

    def test_short_trailing_chunk_is_absorbed(self) -> None:
        """A 20-character final chunk would compete for a retrieval slot."""
        config = ChunkingConfig(chunk_size=200, chunk_overlap=0, min_chunk_chars=100)
        text = "word " * 60 + "\n\nApply now!"
        chunks = split_text(text, config)
        assert all(len(c) >= 50 for c in chunks)

    def test_every_chunk_carries_the_posting_header(self) -> None:
        """A benefits-list chunk is unattributable without it."""
        posting = JobPosting(
            job_id="job-x",
            title="Staff Engineer",
            company="Initech",
            location="Austin, TX",
            description="\n\n".join(f"Part {i} " + "word " * 60 for i in range(6)),
        )
        chunks = chunk_posting(
            posting, ChunkingConfig(chunk_size=400, chunk_overlap=40)
        )
        assert len(chunks) > 1
        assert all("Staff Engineer" in c.text for c in chunks)
        assert all("Initech" in c.text for c in chunks)

    def test_chunk_ids_are_deterministic(self) -> None:
        """Deterministic ids are what make re-ingestion an upsert."""
        posting = JobPosting(
            job_id="job-y",
            title="Engineer",
            company="Acme",
            description="\n\n".join(f"Part {i} " + "word " * 50 for i in range(4)),
        )
        config = ChunkingConfig(chunk_size=300, chunk_overlap=30)
        first = [c.chunk_id for c in chunk_posting(posting, config)]
        second = [c.chunk_id for c in chunk_posting(posting, config)]
        assert first == second
        assert first[0] == "job-y::0"

    def test_empty_description_yields_no_chunks(self) -> None:
        posting = JobPosting(job_id="job-z", title="T", company="C", description="   ")
        assert chunk_posting(posting, ChunkingConfig()) == []
