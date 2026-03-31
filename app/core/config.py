from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "LangChain AI Agent"
    app_version: str = "0.2.0"
    ollama_base_url: str = "http://ollama:11434"
    ollama_chat_model: str = "qwen2.5:7b"
    ollama_embedding_model: str = "nomic-embed-text"
    temperature: float = 0.0
    request_timeout_seconds: float = 120.0
    warmup_enabled: bool = True
    ollama_num_ctx: int = 8192
    agent_max_iterations: int = 4
    knowledge_base_dir: Path = BASE_DIR / "data" / "knowledge"
    faiss_index_dir: Path = BASE_DIR / "data" / ".faiss"
    chunk_size: int = 700
    chunk_overlap: int = 120
    retrieval_top_k: int = 3

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
