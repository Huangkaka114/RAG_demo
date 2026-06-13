from __future__ import annotations

import hashlib
import struct
import re
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_config

_config = get_config()


def _extract_text_from_doc(file_path: str) -> str:
    """Extract text from .doc (Word 97-2003 binary OLE2) file."""
    import olefile

    ole = olefile.OleFileIO(file_path)
    word_stream = ole.openstream("WordDocument").read()

    # Parse FIB to find text boundaries
    fc_min = struct.unpack_from("<I", word_stream, 0x0018)[0]
    fc_max = struct.unpack_from("<I", word_stream, 0x001C)[0]

    if fc_min >= fc_max or fc_max > len(word_stream):
        return ""

    text_bytes = word_stream[fc_min:fc_max]

    # Modern .doc (nFib >= 193) uses UTF-16LE
    try:
        text = text_bytes.decode("utf-16-le")
    except UnicodeDecodeError:
        text = text_bytes.decode("latin-1", errors="ignore")

    # Remove control characters (keep newlines, tabs, and common punctuation)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    result = text.strip()
    ole.close()
    return result


def load_and_split(
    directory: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """Load documents from the doc directory and split into chunks with metadata.

    Only scans the doc/ directory for .txt, .md, and .doc / .docx files.
    Prints a help message and raises FileNotFoundError when no documents are found.

    Args:
        directory: Path to the document directory (defaults to config.document_dir).
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between chunks.

    Returns:
        List of Document objects with metadata (source, chunk_index, total_chunks).
    """
    chunk_size = chunk_size or _config.chunk_size
    chunk_overlap = chunk_overlap or _config.chunk_overlap

    dir_path = Path(directory or _config.document_dir)

    if not dir_path.exists():
        print(f"\n 文档目录不存在: {dir_path}")
        print(" 请创建 doc 目录并添加 .txt、.md 或 .doc / .docx 文档文件")
        raise FileNotFoundError(f"文档目录不存在: {dir_path}")

    raw_docs = []
    doc_files = (
        sorted(dir_path.glob("*.txt"))
        + sorted(dir_path.glob("*.md"))
        + sorted(dir_path.glob("*.docx"))
        + sorted(dir_path.glob("*.doc"))
    )
    for f in doc_files:
        suffix = f.suffix.lower()
        if suffix == ".docx":
            loader = Docx2txtLoader(str(f))
            raw_docs.extend(loader.load())
        elif suffix == ".doc":
            text = _extract_text_from_doc(str(f))
            if text:
                raw_docs.append(
                    Document(page_content=text, metadata={"source": str(f)})
                )
        else:
            loader = TextLoader(str(f), encoding="utf-8")
            raw_docs.extend(loader.load())

    if not raw_docs:
        print(f"\n doc 目录下没有找到文档文件")
        print(f" 请将 .txt、.md 或 .doc / .docx 文档放入 {dir_path.resolve()} 目录")
        print(" 添加后使用 /rebuild 命令重建向量库")
        raise FileNotFoundError("doc 目录下没有文档文件，请添加文件")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "，", "、"],
    )
    chunks = splitter.split_documents(raw_docs)

    total = len(chunks)
    for i, doc in enumerate(chunks):
        doc.metadata["chunk_index"] = i
        doc.metadata["total_chunks"] = total
        if "source" not in doc.metadata:
            doc.metadata["source"] = doc.metadata.get("source", "unknown")

    return chunks


def get_document_hash(chunks: List[Document]) -> str:
    """Compute a stable hash over document chunks to detect content changes."""
    h = hashlib.md5()
    for doc in chunks:
        h.update(doc.page_content.encode("utf-8"))
    return h.hexdigest()
