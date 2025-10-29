"""
Application configuration management using Pydantic Settings.
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    openai_api_key: str
    anthropic_api_key: Optional[str] = None
    zillow_api_key: Optional[str] = None
    realtor_api_key: Optional[str] = None
    
    # Database
    database_url: str = "sqlite:///./mortgage_concierge.db"
    redis_url: str = "redis://localhost:6379"
    
    # Application
    api_secret_key: str
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    environment: str = "development"
    
    # Vector Store
    chroma_persist_dir: str = "./data/chroma"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # LLM Configuration
    default_llm_provider: str = "openai"
    default_model: str = "gpt-4-turbo-preview"
    max_tokens: int = 4000
    temperature: float = 0.7
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
