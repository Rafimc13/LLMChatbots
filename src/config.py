from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAG_DOCS_DIR = DATA_DIR / "rag_docs"
RAG_INDEX_PATH = DATA_DIR / "rag_index.json"
SESSION_DB_PATH = DATA_DIR / "conversation_history.db"

load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / "secrets.env")


@dataclass(slots=True)
class Settings:
    api_key: str | None = os.getenv("OPENAI_API_KEY")
    organization: str | None = os.getenv("OPENAI_ORGANIZATION")
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    tool_model: str = os.getenv("OPENAI_TOOL_MODEL", os.getenv("OPENAI_CHAT_MODEL", "gpt-5.2"))
    agent_model: str = os.getenv("OPENAI_AGENT_MODEL", os.getenv("OPENAI_CHAT_MODEL", "gpt-5.2"))
    embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    max_completion_tokens: int = int(os.getenv("OPENAI_MAX_COMPLETION_TOKENS", "700"))
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "3"))


def get_settings() -> Settings:
    return Settings()
