"""Central configuration — loaded from .env and config.yaml."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "config.yaml"


def _load_yaml() -> dict:
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open() as f:
            return yaml.safe_load(f) or {}
    return {}


_yaml = _load_yaml()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ── Secrets (from .env) — field names match env var names case-insensitively
    anthropic_api_key: str = ""
    langchain_api_key: str = ""
    langchain_project: str = "ai-finance-assistant"
    langchain_tracing_v2: str = "false"
    langchain_endpoint: str = "https://api.smith.langchain.com"
    alpha_vantage_api_key: str = ""
    app_env: str = "development"
    log_level: str = "INFO"

    # ── LLM settings (from yaml) ───────────────────────────────────────
    llm_model: str = _yaml.get("llm", {}).get("model", "claude-sonnet-4-5")
    llm_max_tokens: int = _yaml.get("llm", {}).get("max_tokens", 4096)
    llm_temperature: float = _yaml.get("llm", {}).get("temperature", 0.3)

    # ── RAG settings ───────────────────────────────────────────────────
    chroma_collection: str = _yaml.get("rag", {}).get("collection_name", "finance_knowledge_base")
    chroma_persist_dir: str = str(ROOT_DIR / _yaml.get("rag", {}).get("persist_directory", "./data/chroma_db").lstrip("./"))
    knowledge_base_dir: str = str(ROOT_DIR / _yaml.get("rag", {}).get("knowledge_base_dir", "./data/knowledge_base").lstrip("./"))
    rag_chunk_size: int = _yaml.get("rag", {}).get("chunk_size", 500)
    rag_chunk_overlap: int = _yaml.get("rag", {}).get("chunk_overlap", 50)
    rag_top_k: int = _yaml.get("rag", {}).get("top_k", 5)
    embedding_model: str = _yaml.get("rag", {}).get("embedding_model", "all-MiniLM-L6-v2")

    # ── Market data ────────────────────────────────────────────────────
    market_cache_ttl: int = _yaml.get("market_data", {}).get("cache_ttl_seconds", 300)
    market_max_retries: int = _yaml.get("market_data", {}).get("max_retries", 3)

    # ── Guardrails ─────────────────────────────────────────────────────
    max_input_length: int = _yaml.get("guardrails", {}).get("max_input_length", 1000)
    min_input_length: int = _yaml.get("guardrails", {}).get("min_input_length", 3)
    disclaimer: str = _yaml.get("guardrails", {}).get(
        "disclaimer",
        "⚠️ This assistant provides financial education only, not professional advice.",
    )

    # ── UI ─────────────────────────────────────────────────────────────
    page_title: str = _yaml.get("ui", {}).get("page_title", "AI Finance Assistant")
    page_icon: str = _yaml.get("ui", {}).get("page_icon", "💰")

    def setup_langsmith(self) -> None:
        """Push LangSmith env vars so LangChain picks them up automatically."""
        os.environ["LANGCHAIN_TRACING_V2"] = self.langchain_tracing_v2
        os.environ["LANGCHAIN_ENDPOINT"] = self.langchain_endpoint
        os.environ["LANGCHAIN_PROJECT"] = self.langchain_project
        if self.langchain_api_key:
            os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.setup_langsmith()
    return s
