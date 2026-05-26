"""
与子目标脚本中 REAL / exec_py WM 相同的「候选并行分支」语义：每个动作从**同一真机快照**
构造 ObjList，再在 PoEWorldModel 上做 rollout（各候选：**首帧动作 + (--fire-commit-chain-len−1)×NOOP**；长度为 1 时退化为单步）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from mindstudio.subgoal_montezuma.lookahead_tables import micro_actions_for_branch_preview

from mindstudio.poeworld_wm.ocatari_bridge import (
    player_xy_from_obj_list,
    real_objects_snapshot_to_obj_list,
)
from mindstudio.poeworld_wm.step import rollout_actions_on_obj_list


def build_poe_wm_one_step_branch_table(
    world_model: Any,
    *,
    actions: List[str],
    real_objects_snapshot: Optional[Dict[str, Any]],
    noop_action: str,
    fire_commit_chain_len: int,
    lives_from_compact: Dict[str, Any],
    det: bool,
    prog: logging.Logger,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, int]:
    """
    仅支持 **current-real-state** 风格：每分支从 `real_objects_snapshot` 重建 ObjList，
    不做 PoE 内部 history_replay（避免与 ALE 漂移）。

    返回与 _build_wm_one_step_branch_table 相同形态。
    """
    compact: Dict[str, Any] = {}
    full_table: Dict[str, Any] = {}
    speculative_steps = 0
    fc_len = max(1, int(fire_commit_chain_len))
    lives_fb = lives_from_compact.get("lives")
    snap_mode = "poe_checkpoint_current_real_state"

    def _micro(primary: str) -> List[str]:
        return micro_actions_for_branch_preview(primary, noop_action, fc_len)

    for cand in actions:
        try:
            base = real_objects_snapshot_to_obj_list(real_objects_snapshot or {})
            micro = _micro(cand)
            st = base
            steps_done = 0
            for ma in micro:
                st = rollout_actions_on_obj_list(
                    world_model, st, [ma], memory=None, det=det
                )
                speculative_steps += 1
                steps_done += 1
                if not st or not getattr(st, "objs", None):
                    break

            xy = player_xy_from_obj_list(st)
            if xy is None:
                compact[cand] = {
                    "rollout_error": "poe_empty_or_no_player_xy_after_rollout"
                }
                full_table[cand] = {"rollout_error": compact[cand]["rollout_error"]}
                continue

            c_ent = {
                "player_xy": [xy[0], xy[1]],
                "lives": lives_fb,
                "lookahead_backend": "poe_checkpoint",
            }
            compact[cand] = c_ent
            full_table[cand] = {
                "WM_compact_after": c_ent,
                "micro_actions_simulated": micro[:steps_done],
                "fire_commit_chain_len_requested": fc_len,
                "poe_det": det,
            }
        except Exception as ex:
            prog.warning("poe wm lookahead branch %s failed: %s", cand, ex)
            compact[cand] = {"rollout_error": str(ex)}
            full_table[cand] = {"rollout_error": str(ex)}

    return compact, full_table, snap_mode, "", speculative_steps
