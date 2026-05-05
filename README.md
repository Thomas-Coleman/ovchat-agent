# ovchat — Obsidian Vault Chat Agent

A local RAG (Retrieval-Augmented Generation) agent that lets you have a conversation with your Obsidian vault. Notes are embedded into a vector database and retrieved on demand; a local LLM (via Ollama) answers questions grounded in your own writing.

Everything runs locally — no data leaves your machine.

---

## How it works

```
Obsidian vault (.md files)
        │
        ▼
obsidian_embedding_pipeline.py      ← chunks & embeds notes into ChromaDB
        │
        ▼
ChromaDB (chroma_db/)               ← persistent vector store

User question
        │
        ▼
LangGraph ReAct agent               ← decides which tools to call
        │
        ├── search_vault(query)     ← semantic search over ChromaDB
        └── get_note(path)          ← read full note when needed
        │
        ▼
Ollama (llama3.1)                   ← generates grounded answer with citations
```

The agent is agentic: it can call `search_vault` multiple times with refined queries, and fetch full notes when a chunk lacks sufficient detail — all before composing its answer.

---

## Prerequisites

- **Python 3.11+**
- **[Ollama](https://ollama.com)** running locally with `llama3.1` pulled:
  ```bash
  ollama pull llama3.1
  ```
- An **Obsidian vault** on disk

---

## Setup

```bash
git clone <repo-url> ovchat_agent
cd ovchat_agent

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Edit `config.yaml` to point at your vault and adjust any settings (see [Configuration](#configuration) below).

---

## Building the index

Run the embedding pipeline once to index your vault:

```bash
.venv/bin/python obsidian_embedding_pipeline.py
```

This reads every `.md` file in your vault, chunks it, generates embeddings using `nomic-ai/nomic-embed-text-v1.5`, and stores everything in ChromaDB. On a large vault this can take a while — progress is printed for each note.

A `pipeline_last_run` timestamp file is written when the build completes. Subsequent runs use it to process only changed files (see [Automated updates](#automated-updates)).

---

## Chatting with your vault

### Shell alias (recommended)

Add to your shell config (already done if you followed setup):

```zsh
ovchat() { (cd /path/to/ovchat_agent && .venv/bin/python chat.py "$@"); }
```

Then use from anywhere:

```bash
ovchat                        # start a new session
ovchat --list                 # list all past sessions
ovchat --session <id>         # resume a session by ID
```

### Direct invocation

```bash
.venv/bin/python chat.py
.venv/bin/python chat.py --list
.venv/bin/python chat.py --session <uuid>
.venv/bin/python chat.py --config path/to/config.yaml
```

### Example session

```
Session: 3f2a1b4c-...
Type 'exit' or press Ctrl-C to quit.

You: What do I know about systems thinking?
Assistant: Based on your notes...
  - "Systems Thinking Primer" (Systems/Systems Thinking Primer.md)
  - "Feedback Loops" (Systems/Feedback Loops.md)
  ...

You: exit
```

Sessions persist across runs — conversation history is stored in `checkpoints.db` and session metadata in `sessions.db`.

---

## Direct vault search

For quick lookups without starting a chat session:

```bash
.venv/bin/python query_vault.py "feedback loops"
.venv/bin/python query_vault.py "leadership" -n 10
```

---

## Automated updates

The embedding pipeline runs automatically every 2 hours via a macOS launchd agent. On each incremental run it:

1. Reads the `pipeline_last_run` watermark
2. Re-embeds only notes modified since the last run
3. Removes chunks from ChromaDB for any notes that have been deleted
4. Updates the watermark

### Installing the launchd agent

```bash
cp ovchat.pipeline.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/ovchat.pipeline.plist
```

### Managing the agent

```bash
# Stop scheduled runs
launchctl unload ~/Library/LaunchAgents/ovchat.pipeline.plist

# Trigger a run immediately
launchctl start local.ovchat.pipeline

# View logs
tail -f logs/pipeline.log
tail -f logs/pipeline_error.log
```

---

## Configuration

All settings live in `config.yaml`:

```yaml
llm:
  provider: ollama
  model: llama3.1          # must support tool calling
  base_url: http://localhost:11434
  temperature: 0.0

embedding:
  model: nomic-ai/nomic-embed-text-v1.5

vault:
  path: /path/to/your/obsidian/vault

chromadb:
  path: ./chroma_db
  collection: obsidian_vault

sessions:
  db_path: ./sessions.db
  checkpoints_db_path: ./checkpoints.db

retrieval:
  default_n_results: 5     # chunks returned per search
  max_hops: 3
```

**Note:** The LLM must support tool calling. `llama3.1` works; `gemma3` does not.

---

## Project structure

```
ovchat_agent/
├── agent/
│   ├── config.py                   # typed config loader
│   ├── graph.py                    # LangGraph ReAct agent
│   ├── sessions.py                 # SQLite session management
│   └── tools.py                   # search_vault and get_note tools
├── tests/
│   ├── test_config.py
│   ├── test_embedding_pipeline.py
│   ├── test_sessions.py
│   └── test_tools.py
├── chat.py                         # CLI entry point
├── obsidian_embedding_pipeline.py  # chunking, embedding, indexing
├── query_vault.py                  # standalone search script
├── config.yaml                     # runtime configuration
├── ovchat.pipeline.plist  # launchd schedule
├── chroma_db/                      # vector store (generated)
├── sessions.db                     # session metadata (generated)
├── checkpoints.db                  # LangGraph conversation state (generated)
└── pipeline_last_run               # incremental run watermark (generated)
```

---

## Running tests

```bash
.venv/bin/pytest tests/ -v
```

Tests mock the embedding model and ChromaDB so they run fast without any external dependencies.

---

## Troubleshooting

**"does not support tools" error from Ollama**
The configured model doesn't support tool calling. Switch to `llama3.1` in `config.yaml`.

**Slow first startup**
`chat.py` loads the sentence transformer model on first run. Subsequent `--list` calls skip this entirely.

**Pipeline seems stuck on a note**
Notes with very large embedded images (base64 data URIs) are handled automatically — they're stripped before chunking. If the pipeline stalls, check `logs/pipeline_error.log`.

**ChromaDB collection not found**
The index hasn't been built yet. Run `obsidian_embedding_pipeline.py` first.
