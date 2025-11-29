import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Application settings managed via Pydantic.
    Loads from environment variables or .env file.
    """
    # This tells Pydantic to ignore extra keys in .env instead of crashing
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys
    OPENAI_API_KEY: str

    # Paths
    CHROMA_DB_PATH: str = "./app/data_store/chroma"

    # RAG Config (This was missing before!)
    COLLECTION_NAME_DEFAULT: str = "default_kb"

    # Models
    LLM_MODEL: str = "gpt-4o"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

    # App
    LOG_LEVEL: str = "INFO"

settings = Settings()

# Ensure data directory exists
os.makedirs(settings.CHROMA_DB_PATH, exist_ok=True)