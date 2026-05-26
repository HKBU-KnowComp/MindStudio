"""子目标执行失败轨迹的简短文本摘要（供 prompt / 日志）。"""
from __future__ import annotations

from typing import Any, Dict, List

SUBGOAL_FAILURE_TRACE_MAX_ACTIONS = 10
SUBGOAL_FAILURE_EVENTS_CAP = 16


def failure_trace_lines_from_trajectory(
    full_traj: List[Dict[str, Any]],
    *,
    max_actions: int = SUBGOAL_FAILURE_TRACE_MAX_ACTIONS,
) -> str:
    """Human-readable REAL tail for prompts/logs (matches committed env steps)."""
    if not full_traj:
        return "(empty REAL trajectory)"
    tail = full_traj[-max_actions:] if len(full_traj) > max_actions else full_traj
    lines: List[str] = []
    for row in tail:
        if not isinstance(row, dict):
            continue
        lines.append(
            f"t={row.get('planner_loop_index')}, action={row.get('action')}, "
            f"player={row.get('REAL_player_xy_after')}"
        )
    return "\n".join(lines) if lines else "(no trajectory rows)"
