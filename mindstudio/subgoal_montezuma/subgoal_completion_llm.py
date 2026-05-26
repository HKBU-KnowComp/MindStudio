from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional, Tuple

from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
from mindstudio.subgoal_montezuma.json_spec import extract_json_object_any, normalize_subgoal_completion_spec


def llm_infer_subgoal_completion_spec(
    *,
    goal_text: str,
    subgoal_chain_text: str,
    initial_bundle: Dict[str, Any],
    api_key: str,
    llm_model: str,
    llm_base_url: str,
    llm_temperature: float,
    max_tokens: int,
    prompt_body_template: str,
    system_prompt: str,
    prog: logging.Logger,
) -> Tuple[Dict[str, Any], str, Optional[str]]:
    """
    返回 (spec_dict, raw_model_text, error_or_none)。spec_dict 解析失败时为带 parse_error 外壳。
    """
    initial_json = json.dumps(initial_bundle, ensure_ascii=False, indent=2, default=str)
    user_msg = rpe._format_prompt_template(
        prompt_body_template,
        {
            "goal_text": goal_text,
            "subgoal_chain_text": subgoal_chain_text,
            "initial_snapshot_json": initial_json,
        },
    )
    raw = ""
    try:
        raw = rpe._llm_chat_openai_compatible(
            system=system_prompt,
            user=user_msg,
            model=llm_model,
            temperature=llm_temperature,
            max_tokens=max_tokens,
            base_url=llm_base_url,
            api_key=api_key,
            image_path=None,
        )
    except Exception as ex:
        prog.error("subgoal_completion_spec_llm_failed: %s", ex)
        return (
            {"parse_error": f"llm_exception:{ex}", "subgoals": []},
            raw,
            str(ex),
        )

    parsed, perr = extract_json_object_any(raw or "")
    if parsed is None:
        prog.warning("subgoal_completion_spec parse failed: %s", perr)
        return (
            {"parse_error": perr or "unknown", "raw_head": (raw or "")[:2000], "subgoals": []},
            raw,
            perr,
        )
    normalized = normalize_subgoal_completion_spec(parsed)
    return normalized, raw, None
