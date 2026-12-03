"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings for Azure services, embeddings, and LLM serving."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Azure Blob Storage
    azure_storage_connection_string: str = ""
    azure_blob_container_name: str = "rag-documents"

    # Azure AI Search
    azure_search_endpoint: str = ""
    azure_search_key: str = ""
    azure_search_index_name: str = "rag-hybrid-index"

    # Azure ML & MLflow Tracking
    azure_subscription_id: str = ""
    azure_resource_group: str = "rg-mlops-project"
    azure_ml_workspace: str = "mlw-text-classification"

    # Local CPU Embedding & Chunking Parameters
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384
    chunk_size: int = 500
    chunk_overlap: int = 100

    # LLM Serving (OpenAI-compatible endpoint such as GitHub Models or Groq)
    llm_api_key: str = ""
    llm_base_url: str = "https://models.inference.ai.azure.com"
    llm_model_name: str = "gpt-4o-mini"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance to avoid repeated .env disk reads."""
    return Settings()