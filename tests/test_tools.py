from unittest.mock import MagicMock
from agent.tools import make_tools


def _mock_collection(docs, metas, distances):
    col = MagicMock()
    col.query.return_value = {
        "documents": [docs],
        "metadatas": [metas],
        "distances": [distances],
    }
    return col


def test_search_vault_returns_title_and_path(tmp_path):
    model = MagicMock()
    model.encode.return_value = [[0.1] * 768]
    collection = _mock_collection(
        docs=["Title: SLOs\n\nContent about SLOs"],
        metas=[{"title": "SLOs in Distributed Systems", "path": "SLOs.md", "section": "## Overview", "tags": "sre"}],
        distances=[0.25],
    )
    tools = make_tools(model, collection, str(tmp_path), default_n_results=5)
    search = next(t for t in tools if t.name == "search_vault")
    result = search.invoke({"query": "SLO monitoring"})
    assert "SLOs in Distributed Systems" in result
    assert "SLOs.md" in result
    assert "0.2500" in result


def test_search_vault_no_results(tmp_path):
    model = MagicMock()
    model.encode.return_value = [[0.1] * 768]
    collection = _mock_collection(docs=[], metas=[], distances=[])
    tools = make_tools(model, collection, str(tmp_path), default_n_results=5)
    search = next(t for t in tools if t.name == "search_vault")
    result = search.invoke({"query": "something obscure"})
    assert result == "No results found."


def test_get_note_returns_content(tmp_path):
    note = tmp_path / "SLOs.md"
    note.write_text("# SLOs\n\nFull content here.")
    model = MagicMock()
    tools = make_tools(model, MagicMock(), str(tmp_path), default_n_results=5)
    get_note = next(t for t in tools if t.name == "get_note")
    result = get_note.invoke({"path": "SLOs.md"})
    assert "# SLOs" in result
    assert "Full content here." in result


def test_get_note_missing_returns_error(tmp_path):
    model = MagicMock()
    tools = make_tools(model, MagicMock(), str(tmp_path), default_n_results=5)
    get_note = next(t for t in tools if t.name == "get_note")
    result = get_note.invoke({"path": "missing.md"})
    assert "not found" in result.lower()
