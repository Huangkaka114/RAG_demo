from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Iterator

from langchain_core.documents import Document

from .config import get_config, RAGConfig
from .vector_store import VectorStoreManager
from .retriever import retrieve
from .llm import generate_answer

_config = get_config()


@dataclass
class RAGResult:
    query: str
    answer: str
    sources: List[str] = field(default_factory=list)
    source_docs: List[Document] = field(default_factory=list, repr=False)


class RAGPipeline:
    """End-to-end RAG pipeline orchestrator.

    Usage:
        pipeline = RAGPipeline()
        pipeline.initialize()
        result = pipeline.query("什么是RAG？")
        print(result.answer)
    """

    def __init__(self, config: RAGConfig | None = None):
        self.config = config or _config
        self._vector_store = VectorStoreManager()
        self._initialized = False

    def initialize(self, force_rebuild: bool = False):
        """One-time setup: load documents, build/verify vector store."""
        self._vector_store.initialize(force_rebuild=force_rebuild)
        self._initialized = True

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def query(self, query: str, top_k: int | None = None) -> RAGResult:
        """Run a complete RAG query: retrieve -> augment -> generate."""
        if not self._initialized:
            self.initialize()

        docs = retrieve(query, self._vector_store, top_k=top_k)
        context = "\n\n".join(doc.page_content for doc in docs)
        answer = generate_answer(query, context)

        return RAGResult(
            query=query,
            answer=answer,
            sources=[doc.page_content for doc in docs],
            source_docs=docs,
        )

    def query_stream(
        self, query: str, top_k: int | None = None
    ) -> tuple[List[Document], Iterator[str]]:
        """Run RAG query with streaming response.

        Returns a tuple of (retrieved_docs, token_iterator).
        """
        if not self._initialized:
            self.initialize()

        docs = retrieve(query, self._vector_store, top_k=top_k)
        context = "\n\n".join(doc.page_content for doc in docs)
        token_stream = generate_answer(query, context, stream=True)

        return docs, token_stream

    def rebuild(self):
        """Force rebuild the vector store."""
        self._vector_store.initialize(force_rebuild=True)
        self._initialized = True
