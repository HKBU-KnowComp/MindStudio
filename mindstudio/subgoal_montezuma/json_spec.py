from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple


def extract_json_object_any(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """从模型回复中拉出第一个 JSON object。"""
    if not text or not text.strip():
        return None, "empty_llm_reply"
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s, flags=re.IGNORECASE)
    s = s.strip()
    try:
        obj = json.loads(s)
        return (obj if isinstance(obj, dict) else None), None if isinstance(obj, dict) else "root_not_object"
    except Exception:
        pass
    idx = s.find("{")
    if idx < 0:
        return None, "no_curlybrace"
    depth = 0
    end = None
    for i, ch in enumerate(s[idx:], start=idx):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        return None, "unbalanced_braces"
    try:
        obj = json.loads(s[idx:end])
        return obj, None if isinstance(obj, dict) else "slice_not_object"
    except Exception as ex:
        return None, f"json_parse_failed: {ex}"


def normalize_subgoal_completion_spec(parsed: Dict[str, Any]) -> Dict[str, Any]:
    sg = parsed.get("subgoals")
    if not isinstance(sg, list):
        return {"schema_version": parsed.get("schema_version", 0), "subgoals": [], "warnings": ["missing_subgoals_array"]}
    return parsed
