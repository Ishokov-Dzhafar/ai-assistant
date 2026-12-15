from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
OLLAMA_HOST = "http://localhost:11434"

class Settings(BaseSettings):
    gemini_api_key: str
    chat_model: str = "gemini-3.6-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768
    database_url: str
    ollama_model: str = "qwen3.5:4b"


    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", 
        case_sensitive=False,
        extra="ignore"
    )

settings = Settings()