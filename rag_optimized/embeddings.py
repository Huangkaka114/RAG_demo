from __future__ import annotations

import time
import hashlib
from functools import lru_cache
from typing import List, Sequence

from openai import OpenAI
from langchain_core.embeddings import Embeddings

from .config import get_config

_config = get_config()
_client = OpenAI(api_key=_config.api_key, base_url=_config.base_url)


def _batch_embed(texts: List[str]) -> List[List[float]]:
    """Call Aliyun embedding API with all texts in a single batch request."""
    valid = [t.strip() for t in texts if t.strip()]
    if not valid:
        return [[] for _ in texts]

    last_exc = None
    for attempt in range(_config.max_retries):
        try:
            resp = _client.embeddings.create(
                model=_config.embedding_model,
                input=valid,
            )
            embeddings = [d.embedding for d in resp.data]
            result = []
            idx = 0
            for t in texts:
                if t.strip():
                    result.append(embeddings[idx])
                    idx += 1
                else:
                    result.append([])
            return result
        except Exception as e:
            last_exc = e
            if attempt < _config.max_retries - 1:
                time.sleep(_config.retry_delay * (2 ** attempt))
    raise last_exc


class AliyunEmbeddings(Embeddings):
    """LangChain-compatible Aliyun embeddings with batch API and query cache."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        results = []
        for i in range(0, len(texts), 10):
            batch = texts[i:i + 10]
            results.extend(_batch_embed(batch))
        return results

    def embed_query(self, text: str) -> List[float]:
        return list(_cached_query_embedding(text))


@lru_cache(maxsize=_config.embedding_cache_size)
def _cached_query_embedding(text: str) -> tuple:
    """LRU-cached query embedding. Returns tuple for hashability."""
    emb = _batch_embed([text])[0]
    return tuple(emb)


def embed_query(text: str) -> List[float]:
    return list(_cached_query_embedding(text))


def embed_documents(texts: List[str]) -> List[List[float]]:
    return AliyunEmbeddings().embed_documents(texts)


class AliyunEmbeddingBatch:
    """High-level batch embedding helper with local cache via content hash."""

    def __init__(self):
        self._cache: dict[str, List[float]] = {}

    def _hash(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        uncached = []
        uncached_indices = []
        results = [None] * len(texts)

        for i, t in enumerate(texts):
            key = self._hash(t)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached.append(t)
                uncached_indices.append(i)

        if uncached:
            new_embeddings = _batch_embed(uncached)
            for idx, emb in zip(uncached_indices, new_embeddings):
                results[idx] = emb
                self._cache[self._hash(texts[idx])] = emb

        return results

    def clear_cache(self):
        self._cache.clear()
