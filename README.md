# Document Q&A Application

A clean, easy-to-use Retrieval-Augmented Generation (RAG) system built with Streamlit, LangChain, ChromaDB, and Groq. It allows users to upload up to 3 PDF documents and naturally ask questions about them, returning specific sources (with page numbers) alongside the generated answers.

## Setup Instructions

### Prerequisites
- Python 3.10+ (for local running)
- Docker Desktop (for container running)
- An active Groq API Key

### Single-Command Run (Docker Recommended)
1. Clone the repository.
2. Ensure Docker and Docker Compose are installed.
3. Run the following command from the root folder:

```bash
docker compose up --build
```
> The application will be accessible at [http://localhost:8501](http://localhost:8501).

*(Optional)* You can create a `.env` file copied from `.env.example` to supply your API key automatically: `GROQ_API_KEY=your_key_here`. 
Alternatively, you can just paste the API key directly into the Streamlit UI Sidebar.

### Running Locally (Without Docker)
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\\Scripts\\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Architecture and Approach

- **Frontend/UI (`app.py`):** Streamlit handles the interactive layout and file uploading. A global `try-except` structure captures specific `AppError` exceptions to render clean user-facing error dialogs instead of full stack traces.
- **Core Package (`src/core/`):** 
  - **`config.py`**: Utilizes `pydantic-settings` to robustly parse and validate environment variables (e.g., API keys, chunk sizes, limits).
  - **`logger.py`**: Implements standardized Python logging capturing debug/info/error traces safely to stdout.
  - **`exceptions.py`**: Centralized custom exceptions (e.g., `DocumentProcessingError`, `LLMQueryError`) to distinguish expected application failures from raw code exceptions.
- **Services layer (`src/services/`):**
  - **`document_service.py`**: Encapsulates `PyMuPDFLoader` parsing and `RecursiveCharacterTextSplitter` chunking, retaining page numbers.
  - **`vector_store_service.py`**: Separates ChromaDB connection logic from chunking to maintain pure separation of concerns. Employs `langchain-chroma` natively for LangChain v1.0+ compatibility.
  - **`qa_service.py`**: Integrates `ChatGroq` and LangChain v1.0+ core abstractions via `create_retrieval_chain` pipeline seamlessly.
- **Utils (`src/utils/`):**
  - **`validators.py`**: Ensures all user uploads meet MIME type and size boundaries before entering processing logic.

## Known Limitations

1. **Local Persistent Storage State:** The Chroma DB creates a local folder (`chroma_db`). Under high concurrency or multiple different users in a deployed web environment, this approach would need to be moved to an isolated session-based vector store or a managed Vector DB (like Pinecone) to prevent users from querying each other's documents.
2. **Hardcoded Summarization / Context Windows:** The chunk sizes are optimized for general text. If the PDFs contain highly tabular data or dense images, PyMuPDF might struggle to give semantic structure to the text, reducing RAG quality.
3. **No OCR Support:** Currently relies on embedded text in PDFs. Scanned image PDFs will not work properly.

## Future Improvements (With More Time)

- **Advanced Retrieval Strategies:** Implement Multi-Query extraction (re-writing user queries), or Parent-Child document retrieval for broader context ingestion.
- **User Authentication & Session Management:** Build proper session isolation so multiple users can upload and query their own private documents concurrently.
- **Streaming Tokens:** Implement Streamlit async generators to stream LLM responses token-by-token directly into the UI for a faster perceived response time.
- **Support More Formats:** Expand loaders to handle DOCX, TXT, CSV, and PPTX via Unstructured.io.
- **Hybrid Search:** Combine keyword-based BM25 searching alongside the Vector Euclidean/Cosine similarity (Ensemble Retriever) to handle precise keyword lookup properly.


## Pending Improvements:
1. Check langchain version 1 compatibility with current code
2. If any more issues found, update the code