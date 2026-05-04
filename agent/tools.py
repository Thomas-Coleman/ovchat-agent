from pathlib import Path
from langchain_core.tools import tool, BaseTool


def make_tools(model, collection, vault_path: str, default_n_results: int) -> list[BaseTool]:

    @tool
    def search_vault(query: str, n_results: int = default_n_results) -> str:
        """Search the Obsidian vault for notes relevant to the query. Returns ranked chunks with source citations. Call multiple times with different queries to find more information."""
        encoded = model.encode([query])[0]
        # Handle both numpy arrays and lists
        vec = encoded.tolist() if hasattr(encoded, 'tolist') else encoded
        results = collection.query(query_embeddings=[vec], n_results=n_results)
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]
        if not docs:
            return "No results found."
        lines = []
        for doc, meta, dist in zip(docs, metas, dists):
            lines.append(f"[score={dist:.4f}]  {meta['title']}  —  {meta['path']}")
            if meta.get("section"):
                lines.append(f"Section: {meta['section']}")
            lines.append(doc[:600])
            lines.append("")
        return "\n".join(lines)

    @tool
    def get_note(path: str) -> str:
        """Read the full content of a note by its vault-relative path (e.g. 'SLOs in Distrubuted Systems.md'). Use this when a search chunk lacks sufficient detail."""
        note_path = Path(vault_path) / path
        if not note_path.exists():
            return f"Note not found: {path}"
        return note_path.read_text(encoding="utf-8")

    return [search_vault, get_note]
