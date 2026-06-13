from __future__ import annotations

import os
import json
from typing import List, Optional

import chromadb
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from .config import get_config
from .embeddings import AliyunEmbeddings
from .document import get_document_hash, load_and_split

_config = get_config()
_embeddings = AliyunEmbeddings()


def _delete_existing_collection():
    """Delete existing Chroma collection to allow clean rebuild."""
    try:
        client = chromadb.PersistentClient(path=_config.vector_db_path)
        client.delete_collection(name="langchain")
    except Exception:
        pass


def _cache_path() -> str:
    return os.path.join(_config.vector_db_path, "_doc_hash.json")


def _load_cached_hash() -> Optional[str]:
    path = _cache_path()
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f).get("hash")
        except (json.JSONDecodeError, KeyError):
            return None
    return None


def _save_hash(h: str):
    os.makedirs(_config.vector_db_path, exist_ok=True)
    with open(_cache_path(), "w") as f:
        json.dump({"hash": h}, f)


class VectorStoreManager:
    """Manages the Chroma vector store with incremental indexing.

    On first run: embed all chunks and persist.
    On subsequent runs: check document hash, skip re-embedding if unchanged.
    """

    def __init__(self):
        self.vectorstore: Optional[Chroma] = None

    def initialize(self, force_rebuild: bool = False) -> Chroma:
        chunks = load_and_split()
        current_hash = get_document_hash(chunks)
        cached_hash = _load_cached_hash()

        if (not force_rebuild
                and cached_hash == current_hash
                and self._existing_store_exists()):
            self.vectorstore = Chroma(
                embedding_function=_embeddings,
                persist_directory=_config.vector_db_path,
            )
            return self.vectorstore

        if force_rebuild:
            self.vectorstore = None
            _delete_existing_collection()

        os.makedirs(_config.vector_db_path, exist_ok=True)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=_embeddings,
            persist_directory=_config.vector_db_path,
        )
        _save_hash(current_hash)
        return self.vectorstore

    def _existing_store_exists(self) -> bool:
        sqlite_path = os.path.join(_config.vector_db_path, "chroma.sqlite3")
        return os.path.exists(sqlite_path)

    def get_or_init(self) -> Chroma:
        if self.vectorstore is None:
            self.initialize()
        return self.vectorstore

    def add_documents(self, documents: List[Document]):
        vs = self.get_or_init()
        vs.add_documents(documents)
        chunks = load_and_split()
        _save_hash(get_document_hash(chunks))
