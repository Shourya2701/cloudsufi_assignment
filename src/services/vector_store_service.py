import os
import shutil
from typing import List
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from src.core.config import settings
from src.core.logger import get_logger
from src.core.exceptions import VectorStoreError

logger = get_logger(__name__)

class VectorStoreService:
    """Service to handle vector database initialization, storage, and retrieval."""

    def __init__(self):
        # Validate API Key before initializing embeddings
        settings.validate_api_key()
        
        try:
            self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            self.persist_dir = settings.CHROMA_PERSIST_DIRECTORY
        except Exception as e:
            logger.error("Failed to initialize HuggingFace Embeddings.", exc_info=True)
            raise VectorStoreError(f"Embedding initialization failed: {str(e)}") from e

    def initialize_db(self, documents: List[Document]) -> Chroma:
        """
        Initializes and populates the Chroma vector store. 
        Clears existing database to maintain freshness on new uploads.
        
        Args:
            documents (List[Document]): Processed document chunks to embed.
            
        Returns:
            Chroma: Initialized vector store instance.
            
        Raises:
            VectorStoreError: If saving to vector store fails.
        """
        logger.info("Initializing Vector Store DB with new documents...")
        
        if os.path.exists(self.persist_dir):
            logger.debug(f"Removing old vector DB directory: {self.persist_dir}")
            try:
                shutil.rmtree(self.persist_dir, ignore_errors=True)
            except Exception as e:
                logger.warning(f"Could not remove old vector DB directory. This might cause stale data. Error: {e}")
                
        try:
            vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_dir
            )
            logger.info("Successfully populated vector store with document embeddings.")
            return vector_store
            
        except Exception as e:
            logger.error("Failed to create and persist vector store.", exc_info=True)
            raise VectorStoreError(f"Vector store initialization failed: {str(e)}") from e

    def get_existing_db(self) -> Chroma:
        """
        Retrieves an already initialized vector store from disk.
        
        Returns:
            Chroma: Vector store instance.
            
        Raises:
            VectorStoreError: If retrieval fails.
        """
        logger.debug("Retrieving existing vector store from disk.")
        try:
            return Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings
            )
        except Exception as e:
            logger.error("Failed to retrieve existing vector store.", exc_info=True)
            raise VectorStoreError(f"Failed to load vector store: {str(e)}") from e
