"""Unit tests for text cleaning, chunking boundaries, and deterministic IDs."""

import pytest

from src.ingest import build_deterministic_id, chunk_text, clean_text


def test_clean_text_normalizes_whitespace() -> None:
    raw = "Line one.\r\n\r\n\r\nLine   two.\x00"
    assert clean_text(raw) == "Line one.\n\nLine two."


def test_chunk_text_creates_overlapping_chunks() -> None:
    sample = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(
        text=sample,
        source_file="architecture.md",
        page_number=2,
        chunk_size=200,
        chunk_overlap=40,
    )

    assert len(chunks) > 1
    assert all(c["source_file"] == "architecture.md" for c in chunks)
    assert all(c["page_number"] == 2 for c in chunks)
    # Ensure consecutive chunks share overlapping content
    assert chunks[0]["content"][-20:] in chunks[1]["content"]


def test_chunk_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("Some text", source_file="doc.md", chunk_size=100, chunk_overlap=100)


def test_deterministic_id_is_stable_and_alphanumeric() -> None:
    id1 = build_deterministic_id("my file.pdf", page_number=1, chunk_index=0)
    id2 = build_deterministic_id("my file.pdf", page_number=1, chunk_index=0)
    assert id1 == id2
    assert id1.isalnum()