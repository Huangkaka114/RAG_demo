from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

import sys
sys.stdin.reconfigure(encoding='utf-8')

from dotenv import load_dotenv

load_dotenv()


def _project_root() -> Path:
    """Find project root (parent of rag_optimized package)."""
    return Path(__file__).resolve().parent.parent


class RAGConfig:
    """Centralized RAG configuration, loaded from environment variables."""

    def __init__(self):
        _root = _project_root()
        self.api_key: str = os.getenv("API_KEY", "")
        self.base_url: str = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
        self.llm_model: str = os.getenv("MODEL_NAME", "qwen-turbo")
        self.vector_db_path: str = str(_root / "rag_optimized_chroma")
        self.document_dir: str = str(Path(__file__).resolve().parent / "doc")
        self.chunk_size: int = 500
        self.chunk_overlap: int = 50
        self.top_k: int = 3
        self.score_threshold: float = 0.3
        self.max_retries: int = 3
        self.retry_delay: float = 1.0
        self.llm_temperature: float = 0.1
        self.llm_timeout: int = 30
        self.embedding_cache_size: int = 128

    def validate(self) -> bool:
        if not self.api_key:
            raise ValueError("API_KEY 未配置，请在 .env 文件中设置")
        return True


@lru_cache(maxsize=1)
def get_config() -> RAGConfig:
    cfg = RAGConfig()
    cfg.validate()
    return cfg
