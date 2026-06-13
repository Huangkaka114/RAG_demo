[README.md](https://github.com/user-attachments/files/28914504/README.md)
# RAG Optimized — 检索增强生成问答系统

基于 **阿里云百炼** + **LangChain** + **Chroma** 的生产级 RAG 问答系统。采用模块化设计，支持多种文档格式，具备增量索引、批量嵌入、查询缓存、流式输出与指数退避重试等优化能力。

---

## 一、架构总览

### 1.1 整体架构图

```
                          ┌─────────────────────────────────┐
                          │            .env                 │
                          │  API_KEY / BASE_URL / 模型名     │
                          └──────────────┬──────────────────┘
                                         │
                          ┌──────────────▼──────────────────┐
                          │          config.py              │
                          │   RAGConfig (单例 / @lru_cache)   │
                          └──────────────┬──────────────────┘
                                         │
        ┌────────────────────────────────┼────────────────────────────────┐
        │                                │                                │
        ▼                                ▼                                ▼
┌───────────────┐              ┌─────────────────┐             ┌──────────────────┐
│    main.py    │              │   pipeline.py   │             │   document.py    │
│   CLI 入口     │─────────────▶│   流程编排器      │◄────────────│   文档加载与切分    │
│  交互式问答    │              │  RAGPipeline    │             │  .txt .md .doc   │
└───────────────┘              └───────┬─────────┘             │  .docx 多格式    │
                                       │                       └──────────────────┘
                         ┌─────────────┼─────────────┐
                         │             │             │
                         ▼             ▼             ▼
               ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐
               │ retriever.py│ │   llm.py    │ │ vector_store.py │
               │  Top-K 检索  │ │  提示词+生成  │ │  Chroma 向量库   │
               └──────┬──────┘ └──────┬──────┘ └────────┬────────┘
                      │               │                  │
                      ▼               ▼                  ▼
               ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐
               │  Chroma     │ │ OpenAI SDK  │ │  embeddings.py  │
               │similarity_  │ │ chat.comple-│ │ 阿里云文本嵌入    │
               │search       │ │ tions.create│ │ 批量+LRU+重试    │
               └─────────────┘ └─────────────┘ └─────────────────┘
```

### 1.2 数据流

```
用户输入问题
    │
    ▼
RAGPipeline.query(query)
    │
    ├──► retrieve(query, vector_store, top_k=3)
    │       │
    │       ▼
    │    Chroma.similarity_search(query, k=3)
    │       │
    │       ▼
    │    返回 List[Document]   ← 最相关的 K 个文档片段
    │
    ├──► "\n\n".join(doc.page_content for doc in docs)   → context
    │
    ├──► build_prompt(query, context)
    │       │
    │       ▼
    │    RAG_PROMPT_TEMPLATE.format(context=..., query=...)
    │
    └──► generate(prompt)  →  OpenAI chat.completions.create()
            │
            ▼
        RAGResult(answer, sources, source_docs)
```

### 1.3 向量库初始化流程

```
VectorStoreManager.initialize()
    │
    ├──► load_and_split(directory="doc/")
    │       │
    │       ├── 扫描 *.txt  *.md  *.docx  *.doc
    │       ├── TextLoader / Docx2txtLoader / _extract_text_from_doc
    │       ├── RecursiveCharacterTextSplitter (中文优化分隔符)
    │       └── 返回 List[Document] (含 chunk_index, total_chunks)
    │
    ├──► get_document_hash(chunks)  →  MD5
    │
    ├──► 对比缓存 hash
    │       │
    │       ├── 相同 → 复用本地 Chroma 向量库（零 API 消耗）
    │       │
    │       └── 不同或不存在 → 重新嵌入
    │               │
    │               ├── 删除旧 Chroma collection
    │               ├── embed_documents(chunks) → 阿里云批量嵌入（每批 10 条）
    │               └── Chroma.from_documents() → 持久化到磁盘
```

---

## 二、目录结构

```
rag_optimized/
├── __init__.py           # 包导出：RAGPipeline
├── config.py             # 全局配置（单例，从 .env 加载）
├── embeddings.py         # 文本嵌入服务（批量 + LRU 缓存 + 指数退避重试）
├── document.py           # 文档加载（.txt/.md/.doc/.docx）+ 中文切分 + 哈希变更检测
├── vector_store.py       # Chroma 向量库管理（增量索引 / 全量重建）
├── retriever.py          # Top-K 语义检索
├── llm.py                # LLM 调用（RAG 提示词 + 流式/非流式 + 重试）
├── pipeline.py           # RAG 流程编排（核心入口）
├── main.py               # 交互式 CLI
├── doc/                  # 知识库文档目录
│   ├── *.txt
│   ├── *.md
│   ├── *.doc
│   └── *.docx
└── README.md             # 本文档
```

持久化文件：
```
<project_root>/
├── rag_optimized_chroma/   # Chroma 向量库持久化目录
│   ├── chroma.sqlite3      # 向量 + 元数据存储
│   └── _doc_hash.json      # 文档内容哈希（增量索引判断）
└── .env                    # API Key / 模型配置
```

---

## 三、快速开始

### 3.1 环境要求

- Python 3.10+
- 阿里云百炼 API Key（[获取地址](https://bailian.console.aliyun.com/)）

### 3.2 安装依赖

```bash
pip install langchain langchain-core langchain-community langchain-text-splitters \
            chromadb openai python-dotenv olefile docx2txt
```

### 3.3 配置 .env

在项目根目录创建 `.env` 文件：

```env
API_KEY = sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
BASE_URL = https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME = qwen3.7-plus
EMBEDDING_MODEL = text-embedding-v4
```

| 环境变量 | 必填 | 说明 |
|----------|------|------|
| `API_KEY` | ✅ | 阿里云百炼 API Key |
| `BASE_URL` | - | API 地址，默认 DashScope 兼容端点 |
| `MODEL_NAME` | - | 生成模型，默认 `qwen-turbo`（免费额度有限，推荐付费模型） |
| `EMBEDDING_MODEL` | - | 嵌入模型，默认 `text-embedding-v4`（768 维） |

### 3.4 准备文档

将知识库文件放入 `rag_optimized/doc/` 目录，支持以下格式：

| 格式 | 加载器 | 说明 |
|------|--------|------|
| `.txt` | `TextLoader` | 纯文本，UTF-8 编码 |
| `.md` | `TextLoader` | Markdown 文件 |
| `.docx` | `Docx2txtLoader` | Word 2007+ XML 格式 |
| `.doc` | `_extract_text_from_doc()` | Word 97-2003 二进制 OLE2 格式（自定义解析器） |

### 3.5 运行

**方式一：交互式命令行**

```bash
cd rag_optimized
python main.py
```

**方式二：代码调用**

```python
from rag_optimized import RAGPipeline

pipeline = RAGPipeline()
pipeline.initialize()

result = pipeline.query("你的问题")
print(result.answer)

# 遍历参考来源
for i, src in enumerate(result.sources, 1):
    print(f"[{i}] {src[:100]}...")
```

---

## 四、模块详解

### 4.1 config.py — 全局配置

**设计思路**：集中管理所有可配置参数，单例模式避免重复初始化，所有路径基于项目根目录的绝对路径，不受 CWD 影响。

```python
@lru_cache(maxsize=1)
def get_config() -> RAGConfig:
    cfg = RAGConfig()
    cfg.validate()
    return cfg
```

`@lru_cache(maxsize=1)` 确保 `RAGConfig` 在整个进程生命周期内仅构造一次，所有模块通过 `from .config import get_config; _config = get_config()` 获取同一实例。

**配置项表**：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `api_key` | `str` | `""` | 阿里云 API Key |
| `base_url` | `str` | DashScope 端点 | API 地址 |
| `embedding_model` | `str` | `text-embedding-v4` | 嵌入模型（输出 768 维） |
| `llm_model` | `str` | `qwen-turbo` | 生成模型 |
| `vector_db_path` | `str` | `<root>/rag_optimized_chroma` | 向量库持久化路径 |
| `document_dir` | `str` | `rag_optimized/doc/` | 知识库文档目录 |
| `chunk_size` | `int` | `500` | 文本块最大字符数 |
| `chunk_overlap` | `int` | `50` | 相邻块重叠字符数 |
| `top_k` | `int` | `3` | 检索返回文档数 |
| `score_threshold` | `float` | `0.3` | 相似度阈值（预留） |
| `max_retries` | `int` | `3` | API 调用最大重试次数 |
| `retry_delay` | `float` | `1.0` | 重试基础等待秒数 |
| `llm_temperature` | `float` | `0.1` | LLM 生成温度（低温度 = 更确定） |
| `llm_timeout` | `int` | `30` | API 超时秒数 |
| `embedding_cache_size` | `int` | `128` | 查询嵌入 LRU 缓存条目数 |

运行时修改参数：

```python
from rag_optimized.config import get_config
cfg = get_config()
cfg.top_k = 5
cfg.chunk_size = 800
```

---

### 4.2 embeddings.py — 嵌入服务

**设计思路**：实现 LangChain 标准 `Embeddings` 接口，同时针对阿里云 API 特性做了多层优化。

#### 架构分层

```
用户调用
    │
    ▼
embed_query("文本")           embed_documents(["文1", ..., "文100"])
    │                              │
    ▼                              ▼
_cached_query_embedding()      AliyunEmbeddings.embed_documents()
    │                              │
    ├── @lru_cache(128)            ├── 按 10 条切分批次
    │                              │
    ▼                              ▼
_batch_embed(["文本"])         _batch_embed(["文1"..."文10"])  ← 批量 API 调用
    │                              │
    ▼                              ▼
OpenAI.embeddings.create()     OpenAI.embeddings.create()
    │                              │
    └──── 指数退避重试 (3次) ────────┘
```

#### 核心优化

**1. 批量嵌入（减少 90% API 请求）**

```python
class AliyunEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        for i in range(0, len(texts), 10):   # 每批最多 10 条（阿里云限制）
            batch = texts[i:i + 10]
            results.extend(_batch_embed(batch))
```

100 条文档 → 10 次 API 调用（而非 100 次），大幅降低网络开销和配额消耗。

**2. LRU 查询缓存**

```python
@lru_cache(maxsize=_config.embedding_cache_size)
def _cached_query_embedding(text: str) -> tuple:
    emb = _batch_embed([text])[0]
    return tuple(emb)  # list 不可哈希，转为 tuple
```

相同问题重复查询时直接返回缓存向量，零 API 消耗。`maxsize=128` 覆盖常规交互场景且不占用过多内存。返回 `tuple` 是因为 `@lru_cache` 要求参数和返回值都可哈希。

**3. 指数退避重试**

```python
for attempt in range(_config.max_retries):
    try:
        resp = _client.embeddings.create(...)
        ...
    except Exception as e:
        if attempt < _config.max_retries - 1:
            time.sleep(_config.retry_delay * (2 ** attempt))  # 1s → 2s → 4s
```

网络抖动或 API 限流时自动重试，避免单次失败导致全流程中断。

**4. 内容哈希缓存（`AliyunEmbeddingBatch`）**

```python
class AliyunEmbeddingBatch:
    def embed_batch(self, texts):
        key = self._hash(t)   # MD5 哈希
        if key in self._cache:
            results[i] = self._cache[key]  # 命中缓存
```

适用场景：程序单次运行中多次调用 `embed_batch`，相同文本只嵌入一次。

---

### 4.3 document.py — 文档处理

**设计思路**：统一多格式文档加载入口，中文优化的文本切分策略，通过元数据追踪每个 chunk 的来源。

#### 文档加载流程

```
load_and_split(directory="doc/")
    │
    ├── 检查目录是否存在 → 不存在：打印提示 + 抛出 FileNotFoundError
    │
    ├── glob("*.txt") + glob("*.md") + glob("*.docx") + glob("*.doc")
    │
    ├── 按后缀选择加载器：
    │       .txt/.md  → TextLoader(encoding="utf-8")
    │       .docx     → Docx2txtLoader
    │       .doc      → _extract_text_from_doc()  ← 自定义 OLE2 解析
    │
    ├── 检查是否有内容 → 无内容：打印提示 + 抛出 FileNotFoundError
    │
    ├── RecursiveCharacterTextSplitter（中文优化分隔符）
    │       separators = ["\n\n", "\n", "。", "！", "？", "，", "、"]
    │
    └── 附加元数据 → chunk_index / total_chunks / source
```

#### .doc 二进制解析（`_extract_text_from_doc`）

Word 97-2003 的 `.doc` 格式是 OLE2 复合文档（Compound Document），不同于 `.docx` 的 ZIP+XML 结构。解析步骤：

```
1. olefile.OleFileIO(file)           → 打开 OLE2 容器
2. ole.openstream("WordDocument")    → 读取 WordDocument 流
3. struct.unpack_from("<I", 0x0018)  → fcMin（文本起始偏移）
4. struct.unpack_from("<I", 0x001C)  → fcMax（文本结束偏移）
5. word_stream[fcMin:fcMax]          → 截取文本字节
6. .decode("utf-16-le")              → UTF-16LE 解码（Word 97+ 标准编码）
7. re.sub(控制字符)                   → 清洗非打印字符
```

FIB（File Information Block）是 Word Binary 文件格式的头部结构，`fcMin`/`fcMax` 字段标记了主文本在 WordDocument 流中的起止偏移。

**限制**：此解析器仅提取主文本流，不处理表格、页眉页脚、文本框等复杂元素。对于纯文本型 `.doc` 效果良好。

#### 哈希变更检测

```python
def get_document_hash(chunks: List[Document]) -> str:
    h = hashlib.md5()
    for doc in chunks:
        h.update(doc.page_content.encode("utf-8"))
    return h.hexdigest()
```

将全部文档内容的拼接 MD5 写入 `_doc_hash.json`，供 `VectorStoreManager` 判断是否需要重建向量库。

---

### 4.4 vector_store.py — 向量库管理

**设计思路**：基于 Chroma 的持久化向量存储，核心是增量索引机制——文档未变化时直接复用，变化时全量重建。

```
VectorStoreManager.initialize(force_rebuild=False)
    │
    ├── load_and_split() → 加载 doc/ 目录全部文档
    │
    ├── get_document_hash() → 计算当前内容 MD5
    │
    ├── _load_cached_hash() → 读取上次构建时的哈希
    │
    ├── 判断逻辑：
    │   ┌─────────────────────────────────────┐
    │   │ force_rebuild=False                  │
    │   │ AND cached_hash == current_hash      │
    │   │ AND chroma.sqlite3 存在              │
    │   │                                     │
    │   │   → 复用现有向量库（零 API 调用）      │
    │   │   → Chroma(persist_directory=...)    │
    │   └─────────────────────────────────────┘
    │   ┌─────────────────────────────────────┐
    │   │ force_rebuild=True                  │
    │   │ OR 哈希不匹配 OR 库文件不存在          │
    │   │                                     │
    │   │   → _delete_existing_collection()    │
    │   │   → Chroma.from_documents(chunks)    │
    │   │   → _save_hash(current_hash)         │
    │   └─────────────────────────────────────┘
```

**删除策略**：通过 Chroma HTTP API `delete_collection(name="langchain")` 删除旧集合，而非直接操作 SQLite 文件，避免了 Windows 下的 `PermissionError` 文件锁问题。

---

### 4.5 retriever.py — 检索器

**设计思路**：对 Chroma `similarity_search` 的薄封装，保持简洁。默认 `top_k=3` 在上下文窗口和答案质量之间取得平衡。

```python
def retrieve(query, vector_store_mgr, top_k=None) -> List[Document]:
    top_k = top_k or _config.top_k
    vs = vector_store_mgr.get_or_init()
    return vs.similarity_search(query, k=top_k)
```

`retrieve_as_context()` 便捷方法：检索 → 拼接为单个上下文字符串，无结果时返回 `"无相关信息"`。

---

### 4.6 llm.py — 大模型调用

**设计思路**：RAG 的核心约束在 Prompt 模板中体现——严格限制回答范围，杜绝幻觉。

#### Prompt 模板

```python
RAG_PROMPT_TEMPLATE = """请严格基于以下上下文信息回答用户问题，遵守以下规则：
1. 只使用上下文提供的信息，不编造任何未提及的内容；
2. 用简洁、清晰的中文回答，避免冗余；
3. 如果上下文没有相关信息，直接回答"无法从文档中找到相关答案"。

上下文信息：
{context}

用户问题：{query}"""
```

三条规则的作用：

| 规则 | 解决的问题 |
|------|-----------|
| 只使用上下文信息 | 防止 LLM 利用训练数据编造答案（幻觉） |
| 简洁中文回答 | 避免冗长的"车轱辘话" |
| 明确表达无法回答 | 让用户清楚知道何时该补充文档 |

#### 生成函数

```python
def generate(prompt, stream=False):
    for attempt in range(max_retries):
        try:
            resp = _client.chat.completions.create(
                model=llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,       # 低温度 → 更确定、更忠实于上下文
                timeout=30,
                stream=stream,
            )
            ...
        except Exception:
            time.sleep(retry_delay * (2 ** attempt))   # 指数退避
```

- `temperature=0.1`：极低温度确保答案确定性强，不添加"创意性"内容
- 指数退避重试与 embeddings 模块一致

#### 流式输出

```python
def _stream_tokens(resp) -> Iterator[str]:
    for chunk in resp:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content
```

逐 token 产出，适合打字机效果展示或需要尽早呈现首字延迟的场景。

---

### 4.7 pipeline.py — 流程编排

**设计思路**：`RAGPipeline` 是整个系统的 Facade，对外暴露 `query()` 和 `query_stream()` 两个方法，内部串联检索 → 增强 → 生成全流程。

```python
class RAGPipeline:
    def __init__(self, config=None):
        self.config = config or get_config()
        self._vector_store = VectorStoreManager()
        self._initialized = False

    def initialize(self, force_rebuild=False):
        self._vector_store.initialize(force_rebuild=force_rebuild)
        self._initialized = True

    def query(self, query, top_k=None) -> RAGResult:
        docs = retrieve(query, self._vector_store, top_k=top_k)      # 1. 检索
        context = "\n\n".join(doc.page_content for doc in docs)       # 2. 增强
        answer = generate_answer(query, context)                       # 3. 生成
        return RAGResult(query=query, answer=answer, sources=[...])

    def query_stream(self, query, top_k=None):
        docs = retrieve(query, self._vector_store, top_k=top_k)
        context = "\n\n".join(doc.page_content for doc in docs)
        token_stream = generate_answer(query, context, stream=True)
        return docs, token_stream
```

**RAGResult 数据结构**：

```python
@dataclass
class RAGResult:
    query: str              # 原始问题
    answer: str             # LLM 生成的答案
    sources: List[str]      # 检索到的文档片段文本（供展示）
    source_docs: List[Document]  # 原始 LangChain Document（含完整元数据）
```

**设计决策**：
- `initialize()` 与 `query()` 分离：允许在初始化后多次查询，避免重复加载文档
- `force_rebuild` 参数透传：支持 CLI 的 `/rebuild` 命令
- 懒惰初始化：`query()` 时自动检查 `_initialized`，未初始化则自动调用

---

### 4.8 main.py — 交互式 CLI

| 命令 | 功能 | 实现 |
|------|------|------|
| `任意文本` | 执行 RAG 问答 | `pipeline.query()` |
| `/help` | 显示命令列表 | `_print_help()` |
| `/sources` | 显示上一轮检索到的文档原文 | 读取 `last_result.sources` |
| `/rebuild` | 强制删除并重建向量库 | `pipeline.rebuild()` |
| `/clear` | 清屏 | ANSI 转义序列 `\033[2J\033[H` |
| `exit` | 退出 | `sys.exit(0)` |

**信号处理**：`Ctrl+C` 通过 `signal.SIGINT` 捕获，优雅退出而非打印 traceback。

---

## 五、原版 vs 优化版对比

| 维度 | 原版 `LangChain_Chroma_Rag.py` | 优化版 `rag_optimized/` |
|------|-------------------------------|------------------------|
| **代码结构** | 单文件 166 行 | 8 模块，职责分离 |
| **向量库策略** | 每次查询重建（每次重新嵌入） | 增量索引，MD5 哈希变更检测 |
| **嵌入请求数** | N 条文档 = N 次 API 调用 | N 条文档 = ceil(N/10) 次调用（减少 90%） |
| **查询嵌入** | 每次 API 调用 | LRU 缓存 128 条（相同问题秒级响应） |
| **错误处理** | 单次 try/except | 3 次指数退避重试（1s → 2s → 4s） |
| **文档格式** | 仅 `.txt` | `.txt` `.md` `.docx` `.doc` |
| **文档元数据** | 无 | `source` / `chunk_index` / `total_chunks` |
| **流式输出** | 不支持 | 支持 token 级流式 |
| **文档加载** | 单文件 | 目录批量加载（自动扫描全部文件） |
| **路径处理** | 相对路径 | 项目根绝对路径（不受 CWD 影响） |
| **向量库管理** | 无法重建 | `/rebuild` 一键重建 |
| **交互式 CLI** | 单次运行 | 持续对话 + 多种命令 |
| **中文切分** | 默认分隔符 | `\n\n` → `\n` → `。` → `！` → `？` → `，` → `、` |
| **配置管理** | 硬编码 | `.env` + `RAGConfig` 单例 |

---

## 六、常见问题

**Q: 切换嵌入模型后报错？**

不同模型的输出维度不同（如 `text-embedding-v4` 为 768 维），旧向量库无法匹配。执行 `/rebuild` 重建即可。

**Q: LLM 返回"无法从文档中找到相关答案"？**

这是正常的——说明知识库中没有与问题相关的内容。检查 `doc/` 目录是否已放入相关文档，然后 `/rebuild`。

**Q: API 返回 403 或提示免费额度耗尽？**

`qwen-turbo` 免费额度有限。在 `.env` 中切换为付费模型：
```env
MODEL_NAME = qwen3.7-plus
```

**Q: Windows 下 PermissionError 删除向量库？**

已通过 Chroma API `delete_collection()` 解决，不再直接操作 SQLite 文件。

**Q: .doc 文件解析出的文本不完整？**

`_extract_text_from_doc` 仅提取主文本流（WordDocument stream），不处理表格、页眉页脚、文本框、嵌入对象。如需完整提取，建议将 `.doc` 另存为 `.docx` 或 `.txt`。

**Q: 向量库会越来越大吗？**

不会。每次检测到文档变更后，先删除旧库再全量重建，向量库大小始终与当前 `doc/` 目录内容成正比。
