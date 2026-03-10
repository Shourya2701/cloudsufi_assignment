import streamlit as st
from typing import List
from src.core.exceptions import ValidationError
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

def validate_uploaded_files(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]):
    """
    Validates the uploaded files for count, type, and size.
    
    Args:
        uploaded_files (list): List of Streamlit UploadedFile objects.
        
    Raises:
        ValidationError: If files fail validation checks.
    """
    if not uploaded_files:
        raise ValidationError("No files were uploaded.")
        
    if len(uploaded_files) > settings.MAX_DOCS:
        logger.warning(f"User attempted to upload {len(uploaded_files)} files, exceeding limit of {settings.MAX_DOCS}.")
        raise ValidationError(f"Maximum {settings.MAX_DOCS} documents allowed. You uploaded {len(uploaded_files)}.")

    for file in uploaded_files:
        # Validate File Type Structure
        if file.type != "application/pdf":
            raise ValidationError(f"File '{file.name}' is not a valid PDF document.")
            
        # Validate File Size
        file.seek(0, 2) # Move to end of file
        file_size_mb = file.tell() / (1024 * 1024)
        file.seek(0) # Reset to beginning
        
        if file_size_mb > settings.MAX_FILE_SIZE_MB:
            logger.warning(f"File '{file.name}' size ({file_size_mb:.2f} MB) exceeds limit ({settings.MAX_FILE_SIZE_MB} MB).")
            raise ValidationError(f"File '{file.name}' exceeds the maximum allowed size of {settings.MAX_FILE_SIZE_MB}MB.")
            
    logger.info(f"Successfully validated {len(uploaded_files)} uploaded files.")
