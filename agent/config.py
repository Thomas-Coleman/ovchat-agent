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
