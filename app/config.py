from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    chat_model: str = "gemini-3.8-flash"
    embedding_model: str = "models/gemini-embedding-2"
    transcript_languages: list[str] = ["en", "hi"]
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    data_dir: Path = Path("data")


@lru_cache
def get_settings() -> Settings:
    return Settings()
