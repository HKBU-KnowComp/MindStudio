"""
将 mindstudio / run_wm_plan_execute 使用的真机物体快照（OCAtari 风格 dict 列表）
转为 PoEWorld 的 Obj / ObjList。用于 **current-real-state**：与当前局面一致后再 sample_next_scene。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# 须在 import Obj 之前由调用方执行 set_global_constants("MontezumaRevenge")


def _norm_type(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    s = re.sub(r"[\s\-]+", "_", s)
    return s


# OCAtari / games 可能出现的别名 → PoE montezuma_revenge_wh_dict 键
_TYPE_ALIASES = {
    "conveyerbelt": "conveyer_belt",
    "conveyor_belt": "conveyer_belt",
    "lifecount": "life",
    "playerscore": "score",
    "player": "player",
}


def _apply_poe_tracker_initial_history(obj_list: Any) -> None:
    """
    调用 PoE 自带的 ``update_history_of_new_obj``（old_obj=None），与同文件里
    ``ObjectTracker.update`` 在「第一次见到该物体」时写的 history 一致，避免在
    mindstudio 里复制一份字典逻辑。

    不整包调用 ``ObjectTracker.update``：那会改 id、在无法匹配时清零速度，并依赖
    跨帧 ``prev_obj_coords_dict``，不适合单次快照桥接。
    """
    from classes.envs.object_tracker import update_history_of_new_obj

    for o in obj_list.objs:
        update_history_of_new_obj(None, o, obj_list)


def real_objects_snapshot_to_obj_list(snapshot: Dict[str, Any]) -> Any:
    """
    snapshot: _real_env_all_objects_snapshot(env) → 至少含 "objects": [ {type/category,x,y,w,h,dx?,dy?}, ... ]
    """
    from classes.helper import Constants, Obj, ObjList

    if not isinstance(snapshot, dict):
        raise TypeError("snapshot 必须为 dict")

    objs_in: List[Any] = []
    rows = snapshot.get("objects")
    if not isinstance(rows, list):
        return ObjList([])

    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        typ = _norm_type(row.get("type") or row.get("category"))
        typ = _TYPE_ALIASES.get(typ, typ)
        if typ not in (Constants.game_dict or {}):
            continue
        x = row.get("x")
        y = row.get("y")
        if x is None or y is None:
            continue
        try:
            xi, yi = int(x), int(y)
        except (TypeError, ValueError):
            continue

        o = Obj(game_object=None, obj_type=typ, x=xi, y=yi)
        o.id = int(row.get("id") if row.get("id") is not None else i)

        w, h = row.get("w"), row.get("h")
        if w is not None:
            try:
                o.w = int(w)
            except (TypeError, ValueError):
                pass
        if h is not None:
            try:
                o.h = int(h)
            except (TypeError, ValueError):
                pass

        dx = row.get("dx")
        dy = row.get("dy")
        if dx is not None:
            try:
                o.velocity_x = int(dx)
            except (TypeError, ValueError):
                pass
        if dy is not None:
            try:
                o.velocity_y = int(dy)
            except (TypeError, ValueError):
                pass

        objs_in.append(o)

    out = ObjList(objs_in, no_copy=True)
    _apply_poe_tracker_initial_history(out)
    return out


def player_xy_from_obj_list(obj_list: Any) -> Optional[Tuple[int, int]]:
    from classes.helper import ObjList

    if obj_list is None:
        return None
    if not isinstance(obj_list, ObjList) or not obj_list.objs:
        return None
    for o in obj_list.objs:
        if getattr(o, "obj_type", None) == "player" and not getattr(
            o, "deleted", 0
        ):
            try:
                return int(o.x), int(o.y)
            except (TypeError, ValueError):
                return None
    return None
