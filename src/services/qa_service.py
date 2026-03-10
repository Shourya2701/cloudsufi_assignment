from typing import Dict, Any, List
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

from src.core.config import settings
from src.core.logger import get_logger
from src.core.exceptions import LLMQueryError

logger = get_logger(__name__)

class QAService:
    """Service to handle the RAG Q&A logic using LangChain Chains."""

    def __init__(self, vector_store):
        """
        Initializes the QA Service.
        
        Args:
            vector_store: The initialized VectorStore instance.
        """
        settings.validate_api_key()
        self.vector_store = vector_store
        
        try:
            self.llm = ChatGroq(
                model=settings.MODEL_NAME,
                temperature=0
            )
        except Exception as e:
            logger.error("Failed to initialize ChatGroq.", exc_info=True)
            raise LLMQueryError(f"LLM initialization failed: {str(e)}") from e

        # Define strict instructions for RAG compliance
        self.system_prompt = (
            "You are an expert assistant for answering questions based on provided documents. "
            "Use ONLY the following pieces of retrieved context to answer the question. "
            "If the answer is not in the context, clearly state that you don't know based on the provided documents. "
            "Answer clearly, concisely, and appropriately formatted."
            "\n\nContext:\n{context}"
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "{input}"),
        ])
        
        self.qa_chain = self._build_qa_chain()

    def _build_qa_chain(self):
        """Internal method to assemble the LangChain RAG pipeline using LCEL."""
        logger.debug("Building the QA chain using LCEL.")
        try:
            retriever = self.vector_store.as_retriever(search_kwargs={"k": 6})

            # Process input to get docs and context
            def retrieve_and_format(x):
                docs = retriever.invoke(x["input"])
                context = "\n\n".join([doc.page_content for doc in docs])
                return {
                    "context": context,
                    "input": x["input"],
                    "docs": docs
                }

            # Extract final answer
            def extract_answer(x):
                return {
                    "answer": x["ai_msg"].content,
                    "docs": x["docs"]
                }

            # Build LCEL chain
            chain = (
                RunnableLambda(retrieve_and_format)
                | RunnablePassthrough.assign(ai_msg=self.prompt | self.llm)
                | RunnableLambda(extract_answer)
            )
            return chain
        except Exception as e:
            logger.error("Failed to build QA chain.", exc_info=True)
            raise LLMQueryError(f"QA Chain construction failed: {str(e)}") from e

    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Executes a user question against the QA chain and parses sources.
        Args:
            question (str): The natural language query.
        Returns:
            Dict containing 'answer' (str) and 'sources' (List[str]).
        Raises:
            LLMQueryError: If the invocation fails.
        """
        logger.info(f"Invoking QA chain for question: '{question}'")
        try:
            response = self.qa_chain.invoke({"input": question})
            answer = response.get("answer", "Response generation failed.")
            docs = response.get("docs", [])
            sources = []
            for doc in docs:
                source_name = doc.metadata.get("source", "Unknown file")
                page = doc.metadata.get("page", "Unknown page")
                if isinstance(page, int):
                    page += 1
                sources.append(f"{source_name} (Page {page})")
            unique_sources = list(dict.fromkeys(sources))
            logger.info("Successfully fetched response and extracted sources.")
            return {
                "answer": answer,
                "sources": unique_sources
            }
        except Exception as e:
            logger.error(f"Error querying the LLM logic: {str(e)}", exc_info=True)
            raise LLMQueryError(f"Failed to generate answer: {str(e)}") from e
