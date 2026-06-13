from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from .config import get_config
from .vector_store import VectorStoreManager

_config = get_config()


def retrieve(
    query: str,
    vector_store_mgr: VectorStoreManager,
    top_k: int | None = None,
) -> List[Document]:
    """Retrieve the most relevant documents for a query.

    Args:
        query: The search query.
        vector_store_mgr: Initialized VectorStoreManager.
        top_k: Max documents to return (defaults to config value).

    Returns:
        List of Document objects sorted by relevance (most relevant first).
    """
    top_k = top_k or _config.top_k
    vs = vector_store_mgr.get_or_init()
    return vs.similarity_search(query, k=top_k)


def retrieve_as_context(
    query: str,
    vector_store_mgr: VectorStoreManager,
    top_k: int | None = None,
) -> str:
    """Retrieve and join documents into a single context string."""
    docs = retrieve(query, vector_store_mgr, top_k)
    if not docs:
        return "无相关信息"
    return "\n\n".join(doc.page_content for doc in docs)
