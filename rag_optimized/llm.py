from __future__ import annotations

import time
from datetime import datetime
from typing import Iterator

from openai import OpenAI

from .config import get_config

_config = get_config()
_client = OpenAI(api_key=_config.api_key, base_url=_config.base_url)

RAG_PROMPT_TEMPLATE = """请严格基于以下上下文信息回答用户问题，遵守以下规则：
1. 只使用上下文提供的信息，不编造任何未提及的内容；
2. 用简洁、清晰的中文回答，避免冗余；
3. 如果上下文没有相关信息，直接回答"无法从文档中找到相关答案"。

上下文信息：
{context}

用户问题：{query}"""


def build_prompt(query: str, context: str) -> str:
    return RAG_PROMPT_TEMPLATE.format(context=context, query=query)


def generate(prompt: str, stream: bool = False) -> str | Iterator[str]:
    """Call the LLM to generate a response.

    Args:
        prompt: The complete prompt to send.
        stream: If True, return an iterator yielding tokens.

    Returns:
        Full response string, or a token iterator if stream=True.
    """
    last_exc = None
    for attempt in range(_config.max_retries):
        try:
            resp = _client.chat.completions.create(
                model=_config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=_config.llm_temperature,
                timeout=_config.llm_timeout,
                stream=stream,
            )
            if stream:
                return _stream_tokens(resp)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            last_exc = e
            if attempt < _config.max_retries - 1:
                time.sleep(_config.retry_delay * (2 ** attempt))
    return f"调用失败：{last_exc}"


def _stream_tokens(resp) -> Iterator[str]:
    for chunk in resp:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


def generate_answer(query: str, context: str, stream: bool = False) -> str | Iterator[str]:
    """Convenience: build prompt + generate in one call."""
    prompt = build_prompt(query, context)
    return generate(prompt, stream=stream)
