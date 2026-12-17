import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Default: SQLite so the demo runs anywhere with zero setup.
    # Docker Compose overrides this with PostgreSQL + pgvector.
    database_url: str = os.getenv(
        "DATABASE_URL", "sqlite+aiosqlite:///./clinic.db"
    )
    # LLM provider: offline | gemini | groq | ollama
    # "offline" is a deterministic extractive answerer: no key, no network,
    # answers only from retrieved clinic documents with citations.
    llm_provider: str = os.getenv("LLM_PROVIDER", "offline").lower()
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    embedding_dim: int = 384
    chunk_chars: int = 900
    chunk_overlap: int = 150


settings = Settings()
