"""
从 AgentRunConfig 推导 WM 经验 JSON 字符上限、熵选步数等（随 llm_context_window_tokens 可调）。
"""

from __future__ import annotations

from typing import Any


def resolve_wm_experience_json_max_chars(cfg: Any) -> int:
    """
    induce_rules / generate_wm_exp / generate_wm_all 中 dynamic_records 共用同一 max_chars。
    若设置 wm_experience_json_max_chars > 0 则直接采用；否则由上下文 token 预算换算。
    """
    explicit = getattr(cfg, "wm_experience_json_max_chars", None)
    if explicit is not None and int(explicit) > 0:
        return int(explicit)

    ctx = int(getattr(cfg, "llm_context_window_tokens", 128_000))
    out = int(getattr(cfg, "llm_reserved_output_tokens", 32_768))
    overhead = int(getattr(cfg, "llm_prompt_fixed_overhead_tokens", 8_192))
    usable = max(4_096, ctx - out - overhead)
    cpt = float(getattr(cfg, "llm_chars_per_token_estimate", 3.0))
    frac = float(getattr(cfg, "wm_experience_input_token_fraction", 0.40))
    return max(8_000, int(usable * cpt * frac))


def resolve_entropy_row_budget(cfg: Any, n_transitions: int) -> int:
    """
    refinement 熵选池、结尾 eval 熵选子集等共用的「步数上限」。
    refinement_entropy_budget > 0 时采用；否则按经验 JSON 预算粗估可覆盖的动态行数。
    """
    if n_transitions <= 0:
        return 0
    explicit = getattr(cfg, "refinement_entropy_budget", None)
    if explicit is not None and int(explicit) > 0:
        return min(n_transitions, max(8, int(explicit)))

    mc = resolve_wm_experience_json_max_chars(cfg)
    per = float(getattr(cfg, "entropy_row_budget_chars_per_row_estimate", 550.0))
    derived = int(mc / max(per, 1.0))
    return min(n_transitions, max(32, derived))


def resolve_refinement_lookahead_prompt_max_steps(cfg: Any, n_transitions: int) -> int:
    """注入 refine prompt 的 lookahead 分歧块最多包含多少个时间步小节。"""
    if n_transitions <= 0:
        return 0
    explicit = getattr(cfg, "refinement_lookahead_prompt_max_steps", None)
    if explicit is not None and int(explicit) > 0:
        return min(n_transitions, max(1, int(explicit)))
    return resolve_entropy_row_budget(cfg, n_transitions)
