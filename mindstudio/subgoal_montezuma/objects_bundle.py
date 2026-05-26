from __future__ import annotations

import json
from typing import Any, Dict, Optional


def player_row_from_objects_snapshot(objects_snap: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    objs = objects_snap.get("objects")
    if not isinstance(objs, list):
        return None
    for o in objs:
        if not isinstance(o, dict):
            continue
        typ = str(o.get("type") or o.get("category") or "").upper()
        if "PLAYER" in typ:
            return dict(o)
    return None


def truncate_object_list_inplace(objs_holder: Dict[str, Any], max_objects: int) -> None:
    if not isinstance(objs_holder, dict):
        return
    raw = objs_holder.get("objects")
    if not isinstance(raw, list) or len(raw) <= max_objects:
        return
    objs_holder["objects"] = raw[:max_objects]
    objs_holder["objects_truncated_tail_count"] = len(raw) - max_objects


def bundle_initial_real_for_subgoal_spec(
    env_compact: Dict[str, Any], all_objects_snap: Dict[str, Any], *, max_objects: int = 96
) -> Dict[str, Any]:
    slim = json.loads(json.dumps(all_objects_snap, ensure_ascii=False, default=str))
    truncate_object_list_inplace(slim, max_objects)
    prow = player_row_from_objects_snapshot(all_objects_snap) or {}
    return {
        "REAL_env_compact": env_compact,
        "player_bbox_from_objects_best_effort": {
            k: prow.get(k) for k in ("type", "category", "x", "y", "w", "h", "rgb") if k in prow
        },
        "all_objects_truncated": slim,
    }
