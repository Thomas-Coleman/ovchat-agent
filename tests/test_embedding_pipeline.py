import sys
import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

# Block heavy deps before the pipeline module is imported
sys.modules["sentence_transformers"] = MagicMock()
sys.modules["chromadb"] = MagicMock()

from obsidian_embedding_pipeline import ObsidianEmbeddingPipeline  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def pipeline(tmp_path):
    return ObsidianEmbeddingPipeline(
        vault_path=tmp_path,
        model=MagicMock(),
        excluded={".obsidian", ".trash"},
        chromadb_path=str(tmp_path / "chroma_db"),
    )


def _note(title="Test Note", body="", tags=None, rel_path="test.md"):
    return {
        "title": title,
        "body": body,
        "rel_path": rel_path,
        "metadata": {"tags": tags or []},
    }


# ---------------------------------------------------------------------------
# _strip_data_uris
# ---------------------------------------------------------------------------

def test_strip_data_uris_removes_embedded_image(pipeline):
    text = "![img](data:image/png;base64,ABCDEFGHIJKLMNOPQRSTUVWXYZ)"
    result = pipeline._strip_data_uris(text)
    assert "data:" not in result
    assert "(embedded-image)" in result


def test_strip_data_uris_leaves_normal_links_unchanged(pipeline):
    text = "Check [this](https://example.com) out."
    assert pipeline._strip_data_uris(text) == text


# ---------------------------------------------------------------------------
# _parse_note_lenient
# ---------------------------------------------------------------------------

def test_parse_note_lenient_parses_frontmatter_and_body(pipeline, tmp_path):
    note_file = tmp_path / "simple.md"
    note_file.write_text("---\ntitle: Simple Note\ntags: foo\n---\nBody here.")
    result = pipeline._parse_note_lenient(note_file)
    assert result["metadata"]["title"] == "Simple Note"
    assert result["metadata"]["tags"] == "foo"
    assert result["body"] == "Body here."
    assert result["title"] == "simple"


def test_parse_note_lenient_no_frontmatter(pipeline, tmp_path):
    note_file = tmp_path / "bare.md"
    note_file.write_text("Just a plain body.")
    result = pipeline._parse_note_lenient(note_file)
    assert result["metadata"] == {}
    assert "Just a plain body." in result["body"]


def test_parse_note_lenient_colon_in_value(pipeline, tmp_path):
    note_file = tmp_path / "colon.md"
    note_file.write_text("---\ntitle: Part One: Part Two\nstatus: active\n---\nContent.")
    result = pipeline._parse_note_lenient(note_file)
    # partition on first colon — "Part One: Part Two" becomes value "Part One: Part Two"
    assert "Part One" in result["metadata"]["title"]
    assert result["metadata"]["status"] == "active"


# ---------------------------------------------------------------------------
# parse_note
# ---------------------------------------------------------------------------

def test_parse_note_happy_path(pipeline, tmp_path):
    note_file = tmp_path / "good.md"
    note_file.write_text("---\ntitle: Good Note\ntags:\n  - sre\n---\n# Heading\nContent.")
    result = pipeline.parse_note(note_file)
    assert result["title"] == "good"
    assert "Content" in result["body"]
    assert result["rel_path"] == "good.md"


def test_parse_note_falls_back_to_lenient_on_error(pipeline, tmp_path):
    note_file = tmp_path / "fallback.md"
    note_file.write_text("---\nkey: value\n---\nFallback body.")
    with patch("obsidian_embedding_pipeline.frontmatter.load", side_effect=Exception("parse error")):
        result = pipeline.parse_note(note_file)
    assert "Fallback body." in result["body"]
    assert result["metadata"]["key"] == "value"


def test_parse_note_strips_data_uris_from_body(pipeline, tmp_path):
    note_file = tmp_path / "img.md"
    note_file.write_text("---\ntitle: Image Note\n---\n![x](data:image/png;base64,LONGSTRINGHERE123456)")
    result = pipeline.parse_note(note_file)
    assert "data:" not in result["body"]
    assert "(embedded-image)" in result["body"]


# ---------------------------------------------------------------------------
# make_chunk
# ---------------------------------------------------------------------------

def test_make_chunk_includes_title_in_text(pipeline):
    note = _note(title="My Note", body="content")
    chunk = pipeline.make_chunk(note, "some content")
    assert "Title: My Note" in chunk["text"]


def test_make_chunk_with_tags_includes_tags_in_header(pipeline):
    note = _note(title="Tagged", tags=["sre", "ops"])
    chunk = pipeline.make_chunk(note, "body text")
    assert "Tags: sre ops" in chunk["text"]
    assert chunk["metadata"]["tags"] == "sre,ops"


def test_make_chunk_with_section_includes_section_header(pipeline):
    note = _note(title="Sectioned")
    chunk = pipeline.make_chunk(note, "section body", section="## Overview")
    assert "Section: ## Overview" in chunk["text"]
    assert chunk["metadata"]["section"] == "## Overview"


def test_make_chunk_no_section_uses_empty_string_in_metadata(pipeline):
    note = _note(title="Flat")
    chunk = pipeline.make_chunk(note, "flat body", section=None)
    assert chunk["metadata"]["section"] == ""


# ---------------------------------------------------------------------------
# chunk_note
# ---------------------------------------------------------------------------

def test_chunk_note_short_note_produces_single_chunk(pipeline):
    note = _note(body="Short body with fewer than one hundred fifty words total here ok.")
    chunks = pipeline.chunk_note(note)
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["chunk_index"] == 0


def test_chunk_note_long_note_with_headings_splits_into_sections(pipeline):
    body = "## Section A\n" + "word " * 80 + "\n## Section B\n" + "word " * 80
    note = _note(body=body)
    chunks = pipeline.chunk_note(note)
    assert len(chunks) >= 2
    sections = [c["metadata"]["section"] for c in chunks]
    assert any("Section A" in s for s in sections)
    assert any("Section B" in s for s in sections)


def test_chunk_note_assigns_sequential_chunk_indices(pipeline):
    body = "## A\n" + "word " * 60 + "\n## B\n" + "word " * 60 + "\n## C\n" + "word " * 60
    note = _note(body=body)
    chunks = pipeline.chunk_note(note)
    indices = [c["metadata"]["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# sliding_window
# ---------------------------------------------------------------------------

def test_sliding_window_produces_multiple_chunks_for_long_text(pipeline):
    words = ["word"] * 300
    text = " ".join(words)
    note = _note()
    chunks = pipeline.sliding_window(note, text, max_tokens=100, overlap=20)
    assert len(chunks) > 1


def test_sliding_window_chunks_overlap(pipeline):
    words = [str(i) for i in range(200)]
    text = " ".join(words)
    note = _note()
    chunks = pipeline.sliding_window(note, text, max_tokens=100, overlap=20)
    first_words = set(chunks[0]["text"].split()[-20:])
    second_words = set(chunks[1]["text"].split()[:20])
    # Last 20 words of first chunk should appear near start of second chunk
    # (within the context header + content)
    assert any(w in chunks[1]["text"] for w in list(first_words)[:5])


# ---------------------------------------------------------------------------
# make_id
# ---------------------------------------------------------------------------

def test_make_id_is_stable(pipeline):
    chunk = {"metadata": {"path": "notes/a.md", "section": "## Intro", "chunk_index": 0}}
    assert pipeline.make_id(chunk) == pipeline.make_id(chunk)


def test_make_id_differs_for_different_paths(pipeline):
    chunk_a = {"metadata": {"path": "notes/a.md", "section": "", "chunk_index": 0}}
    chunk_b = {"metadata": {"path": "notes/b.md", "section": "", "chunk_index": 0}}
    assert pipeline.make_id(chunk_a) != pipeline.make_id(chunk_b)


def test_make_id_is_hex_digest(pipeline):
    chunk = {"metadata": {"path": "x.md", "section": "", "chunk_index": 0}}
    result = pipeline.make_id(chunk)
    assert len(result) == 32
    int(result, 16)  # must be valid hex


# ---------------------------------------------------------------------------
# iter_notes
# ---------------------------------------------------------------------------

def test_iter_notes_yields_markdown_files(pipeline, tmp_path):
    (tmp_path / "note_a.md").write_text("# A")
    (tmp_path / "note_b.md").write_text("# B")
    (tmp_path / "readme.txt").write_text("text")
    found = list(pipeline.iter_notes())
    paths = {p.name for p in found}
    assert "note_a.md" in paths
    assert "note_b.md" in paths
    assert "readme.txt" not in paths


def test_iter_notes_skips_excluded_dirs(pipeline, tmp_path):
    excluded_dir = tmp_path / ".obsidian"
    excluded_dir.mkdir()
    (excluded_dir / "config.md").write_text("internal")
    (tmp_path / "real_note.md").write_text("# Real")
    found = {p.name for p in pipeline.iter_notes()}
    assert "real_note.md" in found
    assert "config.md" not in found
