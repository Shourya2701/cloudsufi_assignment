class AppError(Exception):
    """Base class for exceptions in this application."""

class ConfigurationError(AppError):
    """Exception raised for errors in the application configuration."""

class ValidationError(AppError):
    """Exception raised for validation errors (e.g., file type, size)."""

class DocumentProcessingError(AppError):
    """Exception raised during document parsing and chunking."""

class VectorStoreError(AppError):
    """Exception raised during vector store operations."""

class LLMQueryError(AppError):
    """Exception raised during LLM chain execution."""
