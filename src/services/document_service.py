import os
import shutil
import tempfile
from typing import List
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.logger import get_logger
from src.core.exceptions import DocumentProcessingError

logger = get_logger(__name__)

class DocumentService:
    """Service to handle document ingestion, parsing, and chunking."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True
        )

    def process_uploaded_files(self, uploaded_files: list) -> List[Document]:
        """
        Takes Streamlit UploadedFile objects, saves them temporarily, 
        extracts text via PyMuPDF, and splits them into LangChain Documents.
        
        Args:
            uploaded_files: List of uploaded file objects.
            
        Returns:
            List[Document]: Chunked LangChain Document objects with metadata.
            
        Raises:
            DocumentProcessingError: If parsing or chunking fails.
        """
        if not uploaded_files:
            logger.warning("No files provided for processing.")
            return []

        documents = []
        temp_dir = tempfile.mkdtemp()
        logger.info(f"Created temporary directory for processing: {temp_dir}")
        
        try:
            for file in uploaded_files:
                logger.info(f"Processing file: {file.name}")
                file_path = os.path.join(temp_dir, file.name)
                
                # Write file to temp storage
                with open(file_path, "wb") as f:
                    f.write(file.getvalue())
                
                # Load PDF
                loader = PyMuPDFLoader(file_path)
                loaded_docs = loader.load()
                
                if not loaded_docs:
                    logger.warning(f"No content extracted from {file.name}.")
                    continue
                
                # Explicitly set the source metadata to the file name
                for doc in loaded_docs:
                    doc.metadata["source"] = file.name
                    
                documents.extend(loaded_docs)
                logger.debug(f"Extracted {len(loaded_docs)} pages from {file.name}.")
                
            logger.info("Splitting documents into chunks...")
            chunked_docs = self.text_splitter.split_documents(documents)
            logger.info(f"Successfully generated {len(chunked_docs)} chunked documents.")
            
            return chunked_docs
            
        except Exception as e:
            logger.error(f"Error during document processing: {str(e)}", exc_info=True)
            raise DocumentProcessingError(f"Failed to process documents: {str(e)}") from e
            
        finally:
            logger.debug(f"Cleaning up temporary directory: {temp_dir}")
            shutil.rmtree(temp_dir, ignore_errors=True)
