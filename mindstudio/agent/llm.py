from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class LLMResponse:
    raw_text: str
    cleaned_text: str
    parsed_json: Optional[Any] = None


def strip_deepseek_think(text: str) -> str:
    """移除 DeepSeek 的 <think>...</think>（或大小写变体）。"""
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


def extract_fenced_code(text: str) -> str:
    """提取 ```python ...``` 或 ``` ...``` 的第一个代码块。"""
    m = re.search(r"```\s*python\s*\n([\s\S]*?)\n```", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*\n([\s\S]*?)\n```", text)
    if m:
        return m.group(1).strip()
    return text.strip()


def try_parse_json(text: str) -> Optional[Any]:
    # 先直接 json.loads
    try:
        return json.loads(text)
    except Exception:
        pass
    # 再找第一个 {...} 或 [...]
    m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if not m:
        return None
    blob = m.group(1)
    try:
        return json.loads(blob)
    except Exception:
        return None


class DeepInfraClient:
    """
    DeepInfra OpenAI-compatible Chat Completions 客户端。
    默认用于 DeepSeek-R1 文本模型（不支持图像输入）。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_key_env: str = "DEEPINFRA_API_KEY",
        base_url: str = "https://api.deepinfra.com/v1/openai",
        model: str = "deepseek-ai/DeepSeek-R1-0528-Turbo",
        timeout: int = 300,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self.api_key = api_key or os.environ.get(api_key_env)
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p

    def chat(self, prompt: str) -> str:
        from openai import OpenAI

        if not self.api_key:
            raise RuntimeError(
                "未设置 DeepInfra API Key。请设置环境变量 DEEPINFRA_API_KEY 或传入 api_key。"
            )

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            top_p=self.top_p,
            stream=False,
        )
        return resp.choices[0].message.content

    def call_json(self, prompt: str) -> LLMResponse:
        raw = self.chat(prompt)
        cleaned = strip_deepseek_think(raw)
        parsed = try_parse_json(cleaned)
        return LLMResponse(raw_text=raw, cleaned_text=cleaned, parsed_json=parsed)

    def call_code(self, prompt: str) -> LLMResponse:
        raw = self.chat(prompt)
        cleaned = strip_deepseek_think(raw)
        code = extract_fenced_code(cleaned).strip().strip("`").strip()
        return LLMResponse(raw_text=raw, cleaned_text=code, parsed_json=None)

    def embed(self, texts: List[str], model: str = "BAAI/bge-m3") -> List[List[float]]:
        """
        Batch-embed texts via DeepInfra's OpenAI-compatible embeddings endpoint.
        Returns a list of embedding vectors (one per input text).
        """
        from openai import OpenAI

        if not self.api_key:
            raise RuntimeError(
                "未设置 DeepInfra API Key。请设置环境变量 DEEPINFRA_API_KEY 或传入 api_key。"
            )

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

        batch_size = 64
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=model, input=batch)
            sorted_data = sorted(resp.data, key=lambda d: d.index)
            all_embeddings.extend([d.embedding for d in sorted_data])

        return all_embeddings


class DummyLLMClient:
    """
    用于 dry-run：不调用外部 LLM，返回可预测的占位结果。
    """

    def call_json(self, prompt: str) -> LLMResponse:
        # 根据 prompt 关键字给不同的占位
        if "只回答" in prompt and "是/否" in prompt:
            return LLMResponse(raw_text="否", cleaned_text="否", parsed_json="否")
        return LLMResponse(raw_text="{}", cleaned_text="{}", parsed_json={})

    def call_code(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            raw_text="```python\n# dummy world model\n\ndef transition(state, action):\n    return state\n```",
            cleaned_text="# dummy world model\n\ndef transition(state, action):\n    return state\n",
        )

    def embed(self, texts: List[str], model: str = "BAAI/bge-m3") -> List[List[float]]:
        """Dummy: return zero vectors."""
        dim = 1024
        return [[0.0] * dim for _ in texts]

