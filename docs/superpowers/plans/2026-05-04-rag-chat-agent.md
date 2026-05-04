# LangGraph RAG Chat Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a persistent, agentic CLI chat tool that answers questions about an Obsidian vault using a LangGraph ReAct agent backed by ChromaDB semantic search.

**Architecture:** A LangGraph ReAct agent exposes two tools (`search_vault`, `get_note`) against the existing ChromaDB index. Conversations persist across runs via LangGraph's `SqliteSaver` checkpointer keyed by session UUID. A lightweight sessions metadata table (separate SQLite file) powers the `--list` view. All paths, model names, and tuning parameters are driven from `config.yaml`.

**Tech Stack:** LangGraph 0.2+, langchain-ollama, ChatOllama (Gemma3), langgraph-checkpoint-sqlite, ChromaDB, sentence-transformers, PyYAML, SQLite, argparse, pytest

---

## File Structure

| File | Responsibility |
|------|----------------|
| `config.yaml` | All runtime configuration (LLM, paths, retrieval params) |
| `agent/__init__.py` | Empty package marker |
| `agent/config.py` | Loads and validates `config.yaml`, returns typed dataclass |
| `agent/sessions.py` | Creates/lists/resumes sessions; owns the sessions metadata SQLite table |
| `agent/tools.py` | `make_tools()` factory returning `search_vault` and `get_note` LangChain tools |
| `agent/graph.py` | Builds the LangGraph ReAct agent (LLM + tools + checkpointer) |
| `chat.py` | CLI entry point: `--list`, `--session`, `--config` flags + interactive REPL |
| `tests/__init__.py` | Empty package marker |
| `tests/test_config.py` | Config loading and validation |
| `tests/test_sessions.py` | Session CRUD and list preview |
| `tests/test_tools.py` | Tool output formatting with mocked model and collection |

---

### Task 1: Git, dependencies, and project skeleton

**Files:**
- Create: `agent/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Initialize git repository**

```bash
git init
git add obsidian_embedding_pipeline.py query_vault.py chroma_db
git commit -m "chore: initial commit of embedding pipeline and query script"
```

- [ ] **Step 2: Install all required packages**

```bash
.venv/bin/pip install langgraph langgraph-checkpoint-sqlite langchain-ollama pytest
```

Expected: packages install without errors. If `langgraph-checkpoint-sqlite` is not found, try:
```bash
.venv/bin/pip install "langgraph[sqlite]" langchain-ollama pytest
```

- [ ] **Step 3: Verify installs**

```bash
.venv/bin/python -c "import langgraph; import langchain_ollama; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Create package markers**

```bash
mkdir -p agent tests
touch agent/__init__.py tests/__init__.py
```

- [ ] **Step 5: Commit**

```bash
git add agent/__init__.py tests/__init__.py
git commit -m "chore: scaffold agent and tests packages"
```

---

### Task 2: YAML config loader

**Files:**
- Create: `config.yaml`
- Create: `agent/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_config.py`:

```python
import pytest
from agent.config import load_config, AgentConfig

SAMPLE_YAML = """
llm:
  provider: ollama
  model: gemma3:latest
  base_url: http://localhost:11434
  temperature: 0.0

embedding:
  model: nomic-ai/nomic-embed-text-v1.5

vault:
  path: /tmp/test_vault

chromadb:
  path: /tmp/test_chroma
  collection: obsidian_vault

sessions:
  db_path: /tmp/sessions.db
  checkpoints_db_path: /tmp/checkpoints.db

retrieval:
  default_n_results: 5
  max_hops: 3
"""


def test_load_config_returns_agent_config(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(SAMPLE_YAML)
    config = load_config(str(f))
    assert isinstance(config, AgentConfig)
    assert config.llm.model == "gemma3:latest"
    assert config.llm.base_url == "http://localhost:11434"
    assert config.llm.temperature == 0.0
    assert config.embedding.model == "nomic-ai/nomic-embed-text-v1.5"
    assert config.vault.path == "/tmp/test_vault"
    assert config.chromadb.collection == "obsidian_vault"
    assert config.sessions.db_path == "/tmp/sessions.db"
    assert config.sessions.checkpoints_db_path == "/tmp/checkpoints.db"
    assert config.retrieval.default_n_results == 5
    assert config.retrieval.max_hops == 3


def test_load_config_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/bin/pytest tests/test_config.py -v
```

Expected: `ImportError` or `ModuleNotFoundError` — `agent.config` does not exist yet.

- [ ] **Step 3: Create config.yaml**

```yaml
llm:
  provider: ollama
  model: gemma3:latest
  base_url: http://localhost:11434
  temperature: 0.0

embedding:
  model: nomic-ai/nomic-embed-text-v1.5

vault:
  path: /Users/tomcoleman/Documents/Obsidian/Tom's Obsidian Notes

chromadb:
  path: ./chroma_db
  collection: obsidian_vault

sessions:
  db_path: ./sessions.db
  checkpoints_db_path: ./checkpoints.db

retrieval:
  default_n_results: 5
  max_hops: 3
```

- [ ] **Step 4: Create agent/config.py**

```python
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str
    temperature: float


@dataclass
class EmbeddingConfig:
    model: str


@dataclass
class VaultConfig:
    path: str


@dataclass
class ChromaDBConfig:
    path: str
    collection: str


@dataclass
class SessionsConfig:
    db_path: str
    checkpoints_db_path: str


@dataclass
class RetrievalConfig:
    default_n_results: int
    max_hops: int


@dataclass
class AgentConfig:
    llm: LLMConfig
    embedding: EmbeddingConfig
    vault: VaultConfig
    chromadb: ChromaDBConfig
    sessions: SessionsConfig
    retrieval: RetrievalConfig


def load_config(path: str) -> AgentConfig:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p) as f:
        raw = yaml.safe_load(f)
    return AgentConfig(
        llm=LLMConfig(**raw["llm"]),
        embedding=EmbeddingConfig(**raw["embedding"]),
        vault=VaultConfig(**raw["vault"]),
        chromadb=ChromaDBConfig(**raw["chromadb"]),
        sessions=SessionsConfig(**raw["sessions"]),
        retrieval=RetrievalConfig(**raw["retrieval"]),
    )
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/test_config.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add config.yaml agent/config.py tests/test_config.py
git commit -m "feat: add YAML config loader"
```

---

### Task 3: Session management

**Files:**
- Create: `agent/sessions.py`
- Test: `tests/test_sessions.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_sessions.py`:

```python
from agent.sessions import SessionManager, Session


def test_create_session_returns_session_with_uuid(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    session = mgr.create_session()
    assert isinstance(session, Session)
    assert len(session.id) == 36  # UUID4 format: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
    assert session.created_at is not None
    assert session.preview is None


def test_list_sessions_empty(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    assert mgr.list_sessions() == []


def test_list_sessions_returns_all_created(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    s1 = mgr.create_session()
    s2 = mgr.create_session()
    sessions = mgr.list_sessions()
    ids = [s.id for s in sessions]
    assert len(sessions) == 2
    assert s1.id in ids
    assert s2.id in ids


def test_set_preview_truncates_to_120_chars(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    s = mgr.create_session()
    mgr.set_preview(s.id, "x" * 200)
    result = mgr.list_sessions()[0]
    assert len(result.preview) == 120


def test_set_preview_stores_text(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    s = mgr.create_session()
    mgr.set_preview(s.id, "What are my SLO notes?")
    result = mgr.list_sessions()[0]
    assert result.preview == "What are my SLO notes?"


def test_get_session_returns_existing(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    created = mgr.create_session()
    fetched = mgr.get_session(created.id)
    assert fetched.id == created.id


def test_get_session_missing_returns_none(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    assert mgr.get_session("no-such-id") is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
.venv/bin/pytest tests/test_sessions.py -v
```

Expected: `ImportError` — `agent.sessions` does not exist yet.

- [ ] **Step 3: Create agent/sessions.py**

```python
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Session:
    id: str
    created_at: str
    preview: Optional[str]


class SessionManager:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    preview TEXT
                )
            """)

    def create_session(self) -> Session:
        session = Session(
            id=str(uuid.uuid4()),
            created_at=datetime.utcnow().isoformat(),
            preview=None,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, created_at, preview) VALUES (?, ?, ?)",
                (session.id, session.created_at, session.preview),
            )
        return session

    def list_sessions(self) -> list[Session]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, preview FROM sessions ORDER BY created_at DESC"
            ).fetchall()
        return [Session(id=r[0], created_at=r[1], preview=r[2]) for r in rows]

    def set_preview(self, session_id: str, preview: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET preview = ? WHERE id = ?",
                (preview[:120], session_id),
            )

    def get_session(self, session_id: str) -> Optional[Session]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, created_at, preview FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return None if row is None else Session(id=row[0], created_at=row[1], preview=row[2])
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/test_sessions.py -v
```

Expected: `7 passed`

- [ ] **Step 5: Commit**

```bash
git add agent/sessions.py tests/test_sessions.py
git commit -m "feat: add session management with SQLite persistence"
```

---

### Task 4: Vault tools

**Files:**
- Create: `agent/tools.py`
- Test: `tests/test_tools.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tools.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
.venv/bin/pytest tests/test_tools.py -v
```

Expected: `ImportError` — `agent.tools` does not exist yet.

- [ ] **Step 3: Create agent/tools.py**

```python
from pathlib import Path
from langchain_core.tools import tool, BaseTool


def make_tools(model, collection, vault_path: str, default_n_results: int) -> list[BaseTool]:

    @tool
    def search_vault(query: str, n_results: int = default_n_results) -> str:
        """Search the Obsidian vault for notes relevant to the query. Returns ranked chunks with source citations. Call multiple times with different queries to find more information."""
        vec = model.encode([query])[0].tolist()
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/test_tools.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add agent/tools.py tests/test_tools.py
git commit -m "feat: add search_vault and get_note tools"
```

---

### Task 5: LangGraph agent graph

**Files:**
- Create: `agent/graph.py`

No unit tests — the graph composes already-tested components and requires a live LLM. Validated via smoke test in Task 7.

- [ ] **Step 1: Create agent/graph.py**

```python
import sqlite3
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from sentence_transformers import SentenceTransformer
import chromadb

from agent.config import AgentConfig
from agent.tools import make_tools

SYSTEM_PROMPT = """You are a helpful assistant with access to the user's Obsidian notes vault.

When answering questions:
- Use the search_vault tool to find relevant notes. You may call it multiple times with different or refined queries if the first results are insufficient.
- If a chunk lacks enough detail, call get_note with the note's path to read the full note.
- Always cite your sources: include the note title and vault path for every piece of information you use.
- If you cannot find relevant information in the vault after searching, say so clearly.
- Be concise and direct."""


def build_graph(config: AgentConfig):
    embedding_model = SentenceTransformer(config.embedding.model, trust_remote_code=True)

    chroma_client = chromadb.PersistentClient(path=config.chromadb.path)
    collection = chroma_client.get_collection(config.chromadb.collection)

    tools = make_tools(
        model=embedding_model,
        collection=collection,
        vault_path=config.vault.path,
        default_n_results=config.retrieval.default_n_results,
    )

    llm = ChatOllama(
        model=config.llm.model,
        base_url=config.llm.base_url,
        temperature=config.llm.temperature,
    )

    conn = sqlite3.connect(config.sessions.checkpoints_db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    return create_react_agent(
        llm,
        tools=tools,
        checkpointer=checkpointer,
        state_modifier=SYSTEM_PROMPT,
    )
```

> **Note on Gemma3 tool calling:** Gemma3 4B in Ollama lists `completion` and `vision` capabilities but not `tools`. If you see an error like `"model does not support tools"` or the agent never calls any tools, pull a tool-capable model and update `config.yaml`:
> ```bash
> ollama pull llama3.1
> # config.yaml → llm.model: llama3.1
> ```

- [ ] **Step 2: Commit**

```bash
git add agent/graph.py
git commit -m "feat: add LangGraph ReAct agent graph"
```

---

### Task 6: CLI entry point

**Files:**
- Create: `chat.py`

- [ ] **Step 1: Create chat.py**

```python
import argparse
import sys

from agent.config import load_config
from agent.sessions import SessionManager
from agent.graph import build_graph

DEFAULT_CONFIG = "config.yaml"


def cmd_list(manager: SessionManager) -> None:
    sessions = manager.list_sessions()
    if not sessions:
        print("No sessions found.")
        return
    print(f"{'ID':<38}  {'Created':<19}  Preview")
    print("─" * 95)
    for s in sessions:
        created = s.created_at[:19].replace("T", " ")
        preview = (s.preview or "(no messages yet)")[:50]
        print(f"{s.id:<38}  {created:<19}  {preview}")


def cmd_chat(session_id: str, manager: SessionManager, graph) -> None:
    thread_config = {"configurable": {"thread_id": session_id}}
    is_first_message = manager.get_session(session_id).preview is None

    print(f"Session: {session_id}")
    print("Type 'exit' or press Ctrl-C to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        if is_first_message:
            manager.set_preview(session_id, user_input)
            is_first_message = False

        response = graph.invoke(
            {"messages": [("user", user_input)]},
            config=thread_config,
        )
        messages = response.get("messages", [])
        last_ai = next(
            (m for m in reversed(messages) if m.type == "ai" and m.content),
            None,
        )
        if last_ai:
            print(f"Assistant: {last_ai.content}\n")
        else:
            print("Assistant: (no response)\n")


def main():
    parser = argparse.ArgumentParser(description="Chat with your Obsidian vault")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to config.yaml")
    parser.add_argument("--session", metavar="ID", help="Resume an existing session by ID")
    parser.add_argument("--list", action="store_true", help="List all sessions with previews")
    args = parser.parse_args()

    config = load_config(args.config)
    manager = SessionManager(config.sessions.db_path)

    if args.list:
        cmd_list(manager)
        return

    print("Loading model and connecting to vault...")
    graph = build_graph(config)

    if args.session:
        if manager.get_session(args.session) is None:
            print(f"Session not found: {args.session}")
            sys.exit(1)
        session_id = args.session
    else:
        session = manager.create_session()
        session_id = session.id
        print(f"New session: {session_id}\n")

    cmd_chat(session_id, manager, graph)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-test the --list command (no LLM needed)**

```bash
.venv/bin/python chat.py --list
```

Expected: `No sessions found.`

- [ ] **Step 3: Commit**

```bash
git add chat.py
git commit -m "feat: add CLI entry point with --list, --session, and REPL"
```

---

### Task 7: End-to-end smoke test

- [ ] **Step 1: Confirm Ollama is serving**

```bash
curl -s http://localhost:11434/api/tags | python3 -m json.tool | grep '"name"'
```

Expected: `"name": "gemma3:latest"`. If Ollama isn't running: `ollama serve &`

- [ ] **Step 2: Run the full test suite**

```bash
.venv/bin/pytest tests/ -v
```

Expected: all tests pass (config, sessions, tools).

- [ ] **Step 3: Start a new session and ask a question**

```bash
.venv/bin/python chat.py
```

Type: `What notes do I have about SLOs?`

Expected: The agent calls `search_vault`, returns an answer that includes **"SLOs in Distrubuted Systems.md"** as a citation. If the model doesn't call tools (Gemma3 limitation), follow the note in Task 5 to switch to `llama3.1`.

- [ ] **Step 4: Verify session appears in --list**

```bash
.venv/bin/python chat.py --list
```

Expected: One row with session ID, timestamp, and preview of the first question.

- [ ] **Step 5: Resume the session and verify history is preserved**

```bash
.venv/bin/python chat.py --session <id-from-list>
```

Type: `Can you summarize what you just told me?`

Expected: Agent references the previous exchange without searching again.

- [ ] **Step 6: Final commit**

```bash
git add .
git commit -m "chore: add end-to-end smoke test notes to plan"
```
