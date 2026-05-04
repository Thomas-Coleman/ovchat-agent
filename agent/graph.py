import sqlite3
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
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
    from sentence_transformers import SentenceTransformer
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
        prompt=SYSTEM_PROMPT,
    )
