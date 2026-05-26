"""
CLI 辅助：解析要顺序跑完的 DeepInfra 模型 id 列表。

与 scripts/run_mindstudio_montezumarevenge*.py 配合使用。
"""

from __future__ import annotations

import os
from typing import List, Optional

from .schemas import DEFAULT_DEEPINFRA_MODEL

# 常用对比模型示例（DeepInfra model id），仅用于 --help 说明
EXAMPLE_MODEL_IDS = (
    "deepseek-ai/DeepSeek-R1-0528-Turbo",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo",
    "Qwen/Qwen3-14B",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    "anthropic/claude-4-sonnet",
    "google/gemini-2.5-flash",
)

# 模型 context window（tokens）；键为模型 id 的子串，按顺序匹配
# 只需列出与默认 128k 不同的模型
_MODEL_CONTEXT_WINDOWS = [
    ("Qwen3-Max-Thinking",                131_072),
    ("Qwen3-Max",                         131_072),
    ("Qwen3-Coder-480B",                  131_072),
    ("Qwen3-14B",                         131_072),
    ("Qwen3-",                            131_072),
    ("DeepSeek-R1-0528-Turbo",            131_072),   # Turbo 版实际 131K
    ("DeepSeek-R1-Turbo",                 131_072),
    ("DeepSeek-R1-0528",                  163_840),
    ("DeepSeek-R1-Distill-Llama-70B",     131_072),
    ("DeepSeek-R1",                       163_840),
    ("DeepSeek-V4-Pro",                   131_072),
    ("DeepSeek-V",                        131_072),
    ("Llama-4-Scout",                     131_072),
    ("Llama-4-",                          131_072),
    ("Llama-3.3-70B",                     131_072),
    ("Llama-3.1-8B",                      131_072),
    ("claude-4-sonnet",                   200_000),
    ("claude-4",                          200_000),
    ("gemini-2.5-flash",                1_048_576),
    ("gemini-2.5",                      1_048_576),
]

_DEFAULT_CONTEXT_WINDOW = 128_000


def infer_context_window(model_id: str) -> int:
    """Infer the context window size (tokens) for a DeepInfra model id."""
    for substr, tokens in _MODEL_CONTEXT_WINDOWS:
        if substr in model_id:
            return tokens
    return _DEFAULT_CONTEXT_WINDOW


def load_models_from_file(path: str) -> List[str]:
    """每行一个模型 id；空行与以 # 开头的行忽略。"""
    out: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            out.append(s)
    if not out:
        raise ValueError(f"模型列表文件为空或仅含注释: {os.path.abspath(path)}")
    return out


def parse_models_csv(csv: str) -> List[str]:
    parts = [p.strip() for p in csv.split(",")]
    out = [p for p in parts if p]
    if not out:
        raise ValueError("--llm-models 解析后为空，请提供逗号分隔的模型 id")
    return out


def resolve_llm_model_list(
    *,
    llm_model: Optional[str],
    llm_models_csv: Optional[str],
    models_file: Optional[str],
    default_model: str = DEFAULT_DEEPINFRA_MODEL,
) -> List[str]:
    """
    三种来源互斥：--llm-model、--llm-models、--models-file；均未指定则 [default_model]。
    """
    set_flags = sum(
        1
        for v in (llm_model, llm_models_csv, models_file)
        if v is not None and str(v).strip() != ""
    )
    if set_flags > 1:
        raise ValueError("请只指定其一: --llm-model、--llm-models 或 --models-file")

    if models_file:
        return load_models_from_file(models_file.strip())
    if llm_models_csv and llm_models_csv.strip():
        return parse_models_csv(llm_models_csv)
    if llm_model and llm_model.strip():
        return [llm_model.strip()]
    return [default_model]
