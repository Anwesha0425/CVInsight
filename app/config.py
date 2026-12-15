"""Centralised application settings — driven by environment variables / .env."""
from __future__ import annotations

import secrets
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Security & Sessions ---
    secret_key: str = Field(default_factory=lambda: secrets.token_hex(32))

    # --- LLM & Embeddings (active GA Gemini API models) ---
    gemini_api_key: str = ""
    google_api_key: str = ""
    model_name: str = "gemini-3.8-flash"
    embedding_model: str = "gemini-embedding-001"
    st_model_name: str = "all-MiniLM-L6-v2"

    # --- Retrieval & Hybrid Search ---
    vector_index_dir: str = "vector_index/"
    top_candidates: int = 5
    llm_analyze_top_n: int = 3
    hybrid_rrf_k: int = 60
    section_max_chars: int = 800
    section_overlap_chars: int = 120

    # --- Storage & Path Hardening ---
    upload_folder: str = "uploads/"
    db_path: str = "candidates.db"
    allowed_parse_dirs: tuple[str, ...] = ("examples", "uploads")

    # --- Observability: LangSmith ---
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "CVInsight"

    # --- Observability: Langfuse ---
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
