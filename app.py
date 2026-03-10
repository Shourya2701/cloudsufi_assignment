import streamlit as st
import os

from src.core.logger import get_logger
from src.core.config import settings
from src.core.exceptions import AppError, ConfigurationError, ValidationError, DocumentProcessingError, VectorStoreError, LLMQueryError
from src.utils.validators import validate_uploaded_files
from src.services.document_service import DocumentService
from src.services.vector_store_service import VectorStoreService
from src.services.qa_service import QAService

logger = get_logger(__name__)

st.set_page_config(page_title="Document Q&A Configuration", layout="wide")

st.title("📚 Document Q&A App")
st.markdown("Upload up to 3 PDFs and ask questions about them! Powered by RAG.")

# Initialize services in session state to persist them across reruns
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Sidebar for configuration and upload
with st.sidebar:
    st.header("Setup & Upload")
    
    # API Key Handling
    api_key_input = st.text_input("Groq API Key (Required)", type="password", value=settings.GROQ_API_KEY or "")
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input
        settings.GROQ_API_KEY = api_key_input
    
    st.markdown("---")
    
    uploaded_files = st.file_uploader(
        f"Upload PDF documents (Max {settings.MAX_DOCS})", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    
    if st.button("Process Documents", disabled=not uploaded_files):
        with st.spinner("Processing documents..."):
            try:
                # 1. Validation
                validate_uploaded_files(uploaded_files)
                
                # 2. Document Processing
                doc_service = DocumentService()
                documents = doc_service.process_uploaded_files(uploaded_files)
                
                # 3. Vector Store Initialization
                vs_service = VectorStoreService()
                st.session_state.vector_store = vs_service.initialize_db(documents)
                
                # 4. Set processed flag
                st.session_state.processed = True
                
                # 5. Clear old chat history on new upload
                st.session_state.messages = []
                
                st.success(f"Successfully processed {len(documents)} chunks from {len(uploaded_files)} files!")
                logger.info(f"Upload process complete for {len(uploaded_files)} files.")
                
            except ValidationError as ve:
                st.error(f"Validation Error: {str(ve)}")
            except ConfigurationError as ce:
                st.error(f"Configuration Error: {str(ce)}")
            except DocumentProcessingError as dpe:
                st.error(f"Document Error: {str(dpe)}")
            except VectorStoreError as vse:
                st.error(f"Database Error: {str(vse)}")
            except AppError as ae:
                st.error(f"Application Error: {str(ae)}")
            except Exception as e:
                logger.error(f"Unhandled exception during upload: {str(e)}", exc_info=True)
                st.error("An unexpected error occurred. Please check the logs.")

# Main chat interface
if not st.session_state.get("processed", False):
    st.info("👈 Please enter your Groq API Key, upload some PDFs, and click 'Process Documents' to begin.")
else:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("View Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents for context..."):
                try:
                    if not st.session_state.vector_store:
                        # Fallback mapping if session drops the object but keeps the flag
                        vs_service = VectorStoreService()
                        st.session_state.vector_store = vs_service.get_existing_db()

                    qa_service = QAService(st.session_state.vector_store)
                    response_data = qa_service.ask_question(prompt)
                    
                    answer = response_data["answer"]
                    sources = response_data["sources"]
                    
                    st.markdown(answer)
                    if sources:
                        with st.expander("View Sources"):
                            for source in sources:
                                st.markdown(f"- {source}")
                                
                    # Save context 
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                    
                except ConfigurationError as ce:
                    st.error(f"Configuration Issue: {str(ce)}")
                except LLMQueryError as lqe:
                    st.error(f"Generation Error: {str(lqe)}")
                except AppError as ae:
                    st.error(f"App Error: {str(ae)}")
                except Exception as e:
                    logger.error(f"Unhandled exception during QA chain: {str(e)}", exc_info=True)
                    st.error("An unexpected error occurred while generating the answer.")
