from __future__ import annotations

import sys
import signal
from pathlib import Path

sys.stdin.reconfigure(encoding='utf-8')

# 支持直接 python main.py 运行
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "rag_optimized"

from .config import get_config
from .pipeline import RAGPipeline, RAGResult


def _print_banner(config):
    print("=" * 60)
    print("  RAG 问答系统 (Optimized)")
    print(f"  嵌入模型: {config.embedding_model}")
    print(f"  生成模型: {config.llm_model}")
    print("  输入 /help 查看命令，exit 退出")
    print("=" * 60)


def _print_help():
    print("\n命令列表：")
    print("  /help     - 显示此帮助")
    print("  /sources  - 显示上次检索到的文档来源")
    print("  /rebuild  - 强制重建向量库")
    print("  /clear    - 清屏")
    print("  exit      - 退出程序")


def _print_result(result: RAGResult):
    print(f"\n 回答: {result.answer}")

    if result.sources:
        print(f"\n 参考文档 ({len(result.sources)} 条):")
        for i, source in enumerate(result.sources, 1):
            preview = source[:80].replace("\n", " ")
            print(f"  [{i}] {preview}...")


def main():
    config = get_config()

    if not config.api_key:
        print("API_KEY 未配置，请在 .env 文件中设置")
        sys.exit(1)

    _print_banner(config)

    pipeline = RAGPipeline(config)
    try:
        pipeline.initialize()
    except FileNotFoundError:
        sys.exit(1)

    last_result: RAGResult | None = None

    def on_interrupt(sig, frame):
        print("\n\n已退出")
        sys.exit(0)

    signal.signal(signal.SIGINT, on_interrupt)

    while True:
        try:
            query = input("\n 请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出")
            break

        if not query:
            continue

        if query.lower() == "exit":
            print("已退出")
            break

        if query == "/help":
            _print_help()
            continue

        if query == "/rebuild":
            print("正在重建向量库...")
            pipeline.rebuild()
            print("重建完成")
            continue

        if query == "/sources":
            if last_result and last_result.sources:
                print("\n上次检索到的文档来源:")
                for i, source in enumerate(last_result.sources, 1):
                    print(f"[{i}]")
                    print(f"    {source}")
                    print()
            else:
                print("暂无来源信息")
            continue

        if query == "/clear":
            print("\033[2J\033[H", end="")
            _print_banner(config)
            continue

        result = pipeline.query(query)
        last_result = result
        _print_result(result)


if __name__ == "__main__":
    main()
