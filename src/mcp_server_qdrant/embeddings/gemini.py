import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import google.generativeai as genai

from mcp_server_qdrant.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


class GeminiProvider(EmbeddingProvider):
    """
    Embedding provider using Google's Gemini API.
    Supports text-embedding-004 and other Gemini embedding models.
    """

    def __init__(self, model_name: str = "text-embedding-004", api_key: str | None = None):
        """
        Initialize the Gemini provider.
        :param model_name: Name of the Gemini embedding model to use
        :param api_key: Gemini API key (or set GEMINI_API_KEY environment variable)
        """
        self.model_name = model_name
        self.vector_size = 768  # text-embedding-004 produces 768-dimensional vectors

        # Configure API key
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Gemini API key must be provided either as parameter or via GEMINI_API_KEY environment variable"
            )

        genai.configure(api_key=api_key)
        logger.info(f"Initialized Gemini provider with model: {model_name}")

        self.executor = ThreadPoolExecutor(max_workers=4)

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """
        Embed multiple documents.
        :param documents: List of text documents to embed
        :return: List of embedding vectors
        """
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            self.executor, self._embed_documents_sync, documents
        )
        return embeddings

    def _embed_documents_sync(self, documents: list[str]) -> list[list[float]]:
        """
        Synchronous method to embed documents.
        :param documents: List of documents to embed
        :return: List of embedding vectors
        """
        embeddings = []
        for doc in documents:
            result = genai.embed_content(
                model=f"models/{self.model_name}",
                content=doc,
                task_type="retrieval_document",
            )
            embeddings.append(result["embedding"])
        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query.
        :param query: Query text to embed
        :return: Embedding vector
        """
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            self.executor, self._embed_query_sync, query
        )
        return embedding

    def _embed_query_sync(self, query: str) -> list[float]:
        """
        Synchronous method to embed a query.
        :param query: Query to embed
        :return: Embedding vector
        """
        result = genai.embed_content(
            model=f"models/{self.model_name}",
            content=query,
            task_type="retrieval_query",
        )
        return result["embedding"]

    def get_vector_name(self) -> str:
        """
        Get the name identifier for this vector in Qdrant.
        :return: Vector name
        """
        return "gemini-" + self.model_name.replace("/", "-")

    def get_vector_size(self) -> int:
        """
        Get the dimension of the embedding vectors.
        :return: Vector dimension (768 for text-embedding-004)
        """
        return self.vector_size
