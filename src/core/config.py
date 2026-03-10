from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Application configuration via Pydantic for validation and easy access.
    Automatically loads from environment variables or a .env file.
    """
    GROQ_API_KEY: str = Field(default="", description="Groq API Key for LLM")
    CHROMA_PERSIST_DIRECTORY: str = Field(default="./chroma_db", description="Directory to persist Chroma DB")
    MODEL_NAME: str = Field(default="openai/gpt-oss-120b", description="Groq LLM Model Name")
    MAX_DOCS: int = Field(default=3, description="Maximum number of PDFs allowed to be uploaded")
    MAX_FILE_SIZE_MB: int = Field(default=10, description="Maximum file size in MB per document")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def validate_api_key(self):
        """ Manually validates if API key is present before critical operations. """
        if not self.GROQ_API_KEY or len(self.GROQ_API_KEY) < 20:
            from src.core.exceptions import ConfigurationError
            raise ConfigurationError("A valid GROQ_API_KEY must be provided via env or the UI sidebar.")

# Global settings instance
settings = Settings()
