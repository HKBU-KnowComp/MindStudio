#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 montezuma_llm_mindstu_plan_v5.txt 提取的 Montezuma 子目标几何 is_done 判定（序号 1..8）。

适配 run_wm_plan_subgoal_execute_montezuma：state 需含 OCAtari 风格 objects；
history 条目需含 mindstu_runner 同源字段（若干 subgoal 的 is_done 仍依赖 history）：
  action, reward, terminated,
  state_before_compact / state_after_compact（至少含 player_xy）。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

_HISTORY_ADAPTER_ROW_KEYS = ("REAL_player_xy_before", "REAL_player_xy_after")


def build_mindstu_history_from_trajectory_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将 subgoal_execute 轨迹行转为模板里 is_done 期望的 history 结构。"""
    out: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        bxy = row.get("REAL_player_xy_before")
        axy = row.get("REAL_player_xy_after")
        out.append(
            {
                "action": row.get("action"),
                "reward": float(row.get("reward") or 0.0),
                "terminated": bool(row.get("terminated") or False),
                "state_before_compact": {"player_xy": list(bxy) if isinstance(bxy, list) else bxy},
                "state_after_compact": {"player_xy": list(axy) if isinstance(axy, list) else axy},
            }
        )
    return out


def build_runner_state(*, compact: Dict[str, Any], all_objects_snap: Dict[str, Any]) -> Dict[str, Any]:
    objs = all_objects_snap.get("objects") if isinstance(all_objects_snap, dict) else None
    if not isinstance(objs, list):
        objs = []
    return {"objects": objs, "compact": dict(compact) if isinstance(compact, dict) else {}}


# --- 以下为 v5 prompt 中与 is_done 直接相关的 helpers + 判定（略去 plan） ---

# Subgoal 1（下梯到起始下层平台）：与 SG2 共用 y>=116 的台面带；x 区间覆盖梯口落点附近，可按关卡调参。
SG1_DONE_Y_MIN = 116
SG1_DONE_X_MIN = 68
SG1_DONE_X_MAX = 98


def _player_sg1(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        if "player" in str(obj.get("type") or "").lower():
            return obj
    return None


def _player_xy_top_left(state: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    p = _player_sg1(state)
    if p:
        return int(p.get("x", 0)), int(p.get("y", 0))
    xy = (state.get("compact") or {}).get("player_xy")
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        return int(xy[0]), int(xy[1])
    return None


def is_done_subgoal_1(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    xy = _player_xy_top_left(state)
    if not xy:
        return False
    x, y = xy
    return y >= SG1_DONE_Y_MIN and SG1_DONE_X_MIN <= x <= SG1_DONE_X_MAX


def is_done_subgoal_2(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _player_sg1(state)
    if not p:
        return False
    x = int(p.get("x", 0))
    y = int(p.get("y", 0))
    return y >= 116 and x >= 90


def _rope_sg3(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        if "rope" in str(obj.get("type") or "").lower():
            return obj
    return None


def is_done_subgoal_3(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _player_sg1(state)
    if not p:
        return False
    x = int(p.get("x", 0))
    y = int(p.get("y", 0))
    rope = _rope_sg3(state)
    rope_x = int(rope.get("x", 112)) if rope else 112
    return abs((x + 4) - rope_x) <= 12 and 96 <= y <= 112


def _find_sg4(state: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    name_l = name.lower()
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if name_l in t:
            return obj
    return None


def _platforms_sg4(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if "platform" in t:
            out.append(obj)
    return out


def _player_box_sg4(p: Dict[str, Any]) -> Tuple[int, int, int, int]:
    x, y = int(p.get("x", 0)), int(p.get("y", 0))
    w = max(int(p.get("w", 0) or 0), 1)
    h = max(int(p.get("h", 0) or 0), 1)
    return x, y, w, h


def _right_platform_near_rope_sg4(state: Dict[str, Any], rope: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rope:
        return None
    rmid = int(rope.get("x", 0)) + max(int(rope.get("w", 0)) // 2, 1)
    rtop = int(rope.get("y", 0))
    best, best_x2 = None, -1
    for pl in _platforms_sg4(state):
        py = int(pl.get("y", 0))
        if py > 135:
            continue
        if py < rtop - 30:
            continue
        px = int(pl.get("x", 0))
        pw = max(int(pl.get("w", 0) or 0), 1)
        if px + pw < rmid + 2:
            continue
        x2 = px + pw
        if x2 > best_x2:
            best_x2, best = x2, pl
    return best


def _horiz_overlap_sg4(ax: int, aw: int, bx: int, bw: int) -> bool:
    return not (ax + aw < bx or bx + bw < ax)


def _on_platform_feet_sg4(p: Dict[str, Any], pl: Dict[str, Any], y_tol: int = 12) -> bool:
    px, py, pw, ph = _player_box_sg4(p)
    plx = int(pl.get("x", 0))
    ply = int(pl.get("y", 0))
    plw = max(int(pl.get("w", 0) or 0), 1)
    feet = py + ph
    return _horiz_overlap_sg4(px, pw, plx, plw) and abs(feet - ply) <= y_tol


def _recent_xy_stationary_sg4(history: List[Dict[str, Any]], need: int = 2, tol: int = 1) -> bool:
    xs, ys = [], []
    for row in history[-6:]:
        xy = (row.get("state_after_compact") or {}).get("player_xy") or []
        if len(xy) < 2:
            continue
        xs.append(int(xy[0]))
        ys.append(int(xy[1]))
    if len(xs) < need:
        return False
    xs, ys = xs[-need:], ys[-need:]
    return max(xs) - min(xs) <= tol and max(ys) - min(ys) <= tol


def is_done_subgoal_4(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _find_sg4(state, "player")
    rope = _find_sg4(state, "rope")
    if not p or not rope:
        return False
    if not _recent_xy_stationary_sg4(history, need=2, tol=2):
        return False
    pl = _right_platform_near_rope_sg4(state, rope)
    if pl and _on_platform_feet_sg4(p, pl):
        return True
    rx = int(rope.get("x", 0))
    rw = max(int(rope.get("w", 0) or 0), 1)
    rh = max(int(rope.get("h", 0) or 0), 1)
    px, py, pw, ph = _player_box_sg4(p)
    rmid = rx + rw // 2
    if px + pw // 2 <= rmid + 4:
        return False
    ry = int(rope.get("y", 0))
    if py + ph < ry + rh - 10:
        return False
    return True


def _right_ladder_sg5(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    best, bx = None, -1
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if "ladder" not in t:
            continue
        lx = int(obj.get("x", 0))
        if lx > bx:
            bx, best = lx, obj
    return best


def is_done_subgoal_5(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _player_sg1(state)
    if not p:
        return False
    y = int(p.get("y", 0))
    h = max(int(p.get("h", 0) or 0), 12)
    feet_y = y + h
    if y < 125 and feet_y < 155:
        return False
    stable_down = 0
    for row in reversed(history[-12:]):
        if row.get("action") != "DOWN":
            if stable_down:
                break
            continue
        before = (row.get("state_before_compact") or {}).get("player_xy") or []
        after = (row.get("state_after_compact") or {}).get("player_xy") or []
        if len(before) < 2 or len(after) < 2:
            break
        if int(after[1]) <= int(before[1]):
            stable_down += 1
            if stable_down >= 2:
                return True
        else:
            break
    return False


def _find_sg6(state: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    name_l = name.lower()
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if name_l in t:
            return obj
    return None


def _skull_sg6(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for key in ("skull", "enemy"):
        o = _find_sg6(state, key)
        if o:
            return o
    return None


def _box_right_x_sg6(p: Dict[str, Any]) -> int:
    px = int(p.get("x", 0))
    pw = max(int(p.get("w", 0) or 0), 8)
    return px + pw


def is_done_subgoal_6(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _find_sg6(state, "player")
    sk = _skull_sg6(state)
    if not p or not sk:
        return False
    margin = 4
    return _box_right_x_sg6(p) < int(sk.get("x", 999)) - margin


def _left_ladder_sg7(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    best, bx = None, 10**9
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if "ladder" not in t:
            continue
        lx = int(obj.get("x", 0))
        if lx < bx:
            bx, best = lx, obj
    return best


def _left_upper_platform_sg7(state: Dict[str, Any], lad: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not lad:
        return None
    lx = int(lad.get("x", 0))
    lw = max(int(lad.get("w", 0) or 0), 4)
    lm = lx + lw // 2
    best = None
    best_y = 10**9
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if "platform" not in t:
            continue
        px = int(obj.get("x", 0))
        pw = max(int(obj.get("w", 0) or 0), 8)
        py = int(obj.get("y", 0))
        if px <= lm <= px + pw and py < best_y:
            best_y, best = py, obj
    return best


def is_done_subgoal_7(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _player_sg1(state)
    if not p:
        return False
    lad = _left_ladder_sg7(state)
    plat = _left_upper_platform_sg7(state, lad)
    if not plat:
        return False
    py_top = int(p.get("y", 0))
    plat_y = int(plat.get("y", 0))
    if not py_top < plat_y:
        return False
    stable_up = 0
    for row in reversed(history[-14:]):
        if row.get("action") != "UP":
            if stable_up:
                break
            continue
        before = (row.get("state_before_compact") or {}).get("player_xy") or []
        after = (row.get("state_after_compact") or {}).get("player_xy") or []
        if len(before) < 2 or len(after) < 2:
            break
        if int(after[1]) >= int(before[1]):
            stable_up += 1
            if stable_up >= 2:
                return True
        else:
            break
    return False


def _field_key_sg8(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type") or obj.get("category") or "").lower()
        if "key" not in t:
            continue
        if "hud" in t:
            continue
        return obj
    return None


def _overlaps_sg8(a: Dict[str, Any], b: Dict[str, Any], margin: int = 2) -> bool:
    if not a or not b:
        return False
    ax, ay = int(a.get("x", 0)), int(a.get("y", 0))
    aw, ah = int(a.get("w", 0)), int(a.get("h", 0))
    bx, by = int(b.get("x", 0)), int(b.get("y", 0))
    bw, bh = int(b.get("w", 0)), int(b.get("h", 0))
    aw, ah = max(aw, 8), max(ah, 12)
    bw, bh = max(bw, 4), max(bh, 8)
    return not (
        ax + aw < bx - margin
        or bx + bw < ax - margin
        or ay + ah < by - margin
        or by + bh < ay - margin
    )


def is_done_subgoal_8(state: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    p = _player_sg1(state)
    if not p:
        return False
    k = _field_key_sg8(state)
    if k is None:
        return True
    if _overlaps_sg8(p, k):
        return True
    for row in reversed(history[-6:]):
        if float(row.get("reward") or 0) >= 0.3:
            return True
        if row.get("terminated"):
            return True
    return False


IS_DONE_BY_INDEX: Dict[int, Callable[[Dict[str, Any], List[Dict[str, Any]]], bool]] = {
    1: is_done_subgoal_1,
    2: is_done_subgoal_2,
    3: is_done_subgoal_3,
    4: is_done_subgoal_4,
    5: is_done_subgoal_5,
    6: is_done_subgoal_6,
    7: is_done_subgoal_7,
    8: is_done_subgoal_8,
}


def advance_geometry_checkpoint(
    *,
    geom_completed_max: int,
    checkpoint_hist_len_after: Dict[int, int],
    state: Dict[str, Any],
    mindstu_history: List[Dict[str, Any]],
    committed_len: int,
) -> Tuple[int, Dict[int, int]]:
    """
    按顺序至多推进一个 subgoal_* 的几何完成度；返回更新后的 geom_completed_max 与 checkpoint dict。
    checkpoint_hist_len_after[k] = 当 SG k **当前被判定为满足**时的 committed_len（轨迹条数）。
    """
    cand = geom_completed_max + 1
    if cand > 8:
        return geom_completed_max, checkpoint_hist_len_after
    fn = IS_DONE_BY_INDEX.get(cand)
    if fn is None:
        return geom_completed_max, checkpoint_hist_len_after
    try:
        if fn(state, mindstu_history):
            checkpoint_hist_len_after[cand] = int(committed_len)
            return cand, checkpoint_hist_len_after
    except Exception:
        pass
    return geom_completed_max, checkpoint_hist_len_after
