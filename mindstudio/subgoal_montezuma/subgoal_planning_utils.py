from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


def normalize_llm_subgoal_id(parsed: Optional[str], raw_fallback: str = "") -> str:
    if parsed is None:
        p = ""
    else:
        p = str(parsed).strip()
    forced_map = {"下梯子到平台": "subgoal_1"}
    if p in forced_map:
        return forced_map[p]
    lowered = p.lower().replace("-", "_")
    m = re.search(r"subgoal[_\s-]?(\d+)", lowered, flags=re.I)
    if not m:
        m2 = re.search(r"subgoal[_\s-]?(\d+)", (raw_fallback or "").lower())
        if not m2:
            return lowered or "subgoal_unknown"
        return f"subgoal_{int(m2.group(1))}"
    return f"subgoal_{int(m.group(1))}"


def subgoal_index_from_id(sg: str) -> Optional[int]:
    m = re.search(r"(\d+)\s*$", sg.replace("-", "_"))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def montezuma_subgoal1_platform_heuristic(
    snap_compact: Dict[str, Any], branch_compact: Dict[str, Any]
) -> Tuple[bool, Dict[str, Any]]:
    """
    是否在「梯子下完、已到下层平台带」的常见几何状态（左上角 y；DOWN 预览不再明显下降）。
    """
    px = snap_compact.get("player_xy")
    py: Optional[int] = None
    if isinstance(px, list) and len(px) >= 2:
        try:
            py = int(px[1])
        except Exception:
            py = None
    if py is None:
        return False, {"reason": "no_player_xy"}
    down = branch_compact.get("DOWN")
    y_after_down: Optional[int] = None
    if isinstance(down, dict) and isinstance(down.get("player_xy"), list) and len(down["player_xy"]) >= 2:
        try:
            y_after_down = int(down["player_xy"][1])
        except Exception:
            y_after_down = None

    y_plat = 114
    on_platform_band = py >= y_plat
    down_not_descend = False
    if y_after_down is not None:
        down_not_descend = y_after_down <= py + 1

    ok = bool(
        on_platform_band and down_not_descend and isinstance(down, dict) and "rollout_error" not in down
    )
    return ok, {
        "player_y": py,
        "down_preview_y": y_after_down,
        "y_platform_min_used": y_plat,
        "on_platform_band": on_platform_band,
        "down_preview_not_more_down": down_not_descend,
    }


def write_subgoal_planning_failure_log(
    *,
    path: str,
    failed_sg: str,
    attempts_used: int,
    max_attempts: int,
    replay_prefix_summary: Dict[str, Any],
    analytic_lines: List[str],
    llm_tail: List[Dict[str, Any]],
    committed_action_trace_text: str = "",
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    buf: List[str] = []
    buf.append(f"FAILED_SUBGOAL={failed_sg} attempts_used={attempts_used} max={max_attempts}\n")
    buf.append(json.dumps(replay_prefix_summary, ensure_ascii=False, indent=2, default=str))
    buf.append("\n--- ANALYSIS NOTE ---\n")
    buf.extend(analytic_lines)
    if str(committed_action_trace_text or "").strip():
        buf.append("\n--- COMMITTED REAL STEPS (human-readable tail) ---\n")
        buf.append(str(committed_action_trace_text).strip())
    buf.append("\n--- LLM_TAIL (last steps metadata) ---\n")
    buf.append(json.dumps(llm_tail, ensure_ascii=False, indent=2, default=str))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(buf))


def replay_prefix_in_env(env: Any, prefix: List[str], *, level: str, seed: int) -> None:
    env.reset(level_id=level, seed=seed)
    for a in prefix:
        env.step(a)


def read_subgoal_semantic_block_from_plan_template(template_path: Optional[str]) -> str:
    """从与 v3 同构的模板中抽取 final_goal + subgoals 至【ACTION SEMANTICS】/ [ACTION SEMANTICS] 之前的正文；失败则返回空。"""
    if not template_path or not os.path.isfile(template_path):
        return ""
    try:
        with open(template_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return ""
    chunks: List[str] = []
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("【ACTION SEMANTICS】"):
            break
        if stripped.casefold().startswith("[action semantics]"):
            break
        chunks.append(ln)
    return "".join(chunks).strip()
