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
