"""Shims for exec_py WM artifacts that lack get_elements / render_wm_png (common on Assault v2)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from mindstudio.subgoal_montezuma.plan_execute_helpers import _object_type_key

_LIST_STATE_ATTRS = (
    "Player",
    "Enemy",
    "EnemyMissile",
    "MotherShip",
    "PlayerMissileVertical",
)

_TYPE_TO_ATTR = {
    "player": "Player",
    "enemy": "Enemy",
    "enemymissile": "EnemyMissile",
    "mothership": "MotherShip",
    "playermissilevertical": "PlayerMissileVertical",
}

_DEFAULT_WH: Dict[str, Tuple[int, int]] = {
    "player": (8, 8),
    "enemy": (8, 8),
    "enemymissile": (4, 6),
    "mothership": (32, 16),
    "playermissilevertical": (4, 8),
}

_OBJECT_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Player": (72, 160, 72),
    "Enemy": (214, 60, 60),
    "EnemyMissile": (255, 120, 120),
    "MotherShip": (180, 180, 220),
    "PlayerMissileVertical": (255, 255, 80),
}


def is_list_attr_gamestate(state: Any) -> bool:
    return any(isinstance(getattr(state, a, None), list) for a in _LIST_STATE_ATTRS)


def _rect_xywh(obj: Any) -> Tuple[int, int, int, int]:
    rect = getattr(obj, "rect", None)
    if rect is not None:
        x = int(getattr(rect, "x", 0) or 0)
        y = int(getattr(rect, "y", 0) or 0)
        w = int(getattr(rect, "w", None) or getattr(rect, "width", 8) or 8)
        h = int(getattr(rect, "h", None) or getattr(rect, "height", 8) or 8)
        return x, y, w, h
    return (
        int(getattr(obj, "x", 0) or 0),
        int(getattr(obj, "y", 0) or 0),
        int(getattr(obj, "w", 8) or 8),
        int(getattr(obj, "h", 8) or 8),
    )


def _make_wm_object(wm_ns: Dict[str, Any], typ: str, x: int, y: int, w: int, h: int) -> Any:
    gk = _object_type_key(typ)
    w = max(1, int(w))
    h = max(1, int(h))
    go_cls = wm_ns.get("GameObject")
    rect_cls = wm_ns.get("Rect")
    if callable(go_cls):
        try:
            return go_cls(typ, x, y, w, h)
        except TypeError:
            try:
                return go_cls(x, y, w, h, typ)
            except TypeError:
                pass
    if callable(rect_cls):
        rect = rect_cls(x, y, w, h)
        obj = type("WMObj", (), {})()
        setattr(obj, "type", typ)
        setattr(obj, "rect", rect)
        return obj
    try:
        import pygame

        obj = type("WMObj", (), {})()
        setattr(obj, "type", typ)
        setattr(obj, "rect", pygame.Rect(x, y, w, h))
        return obj
    except Exception:
        obj = type("WMObj", (), {})()
        setattr(obj, "type", typ)
        setattr(obj, "x", x)
        setattr(obj, "y", y)
        setattr(obj, "w", w)
        setattr(obj, "h", h)
        return obj


def inject_real_snapshot_into_list_gamestate(
    state: Any,
    real_objects_snapshot: Optional[Dict[str, Any]],
    wm_ns: Dict[str, Any],
) -> None:
    if not is_list_attr_gamestate(state):
        return
    for attr in _LIST_STATE_ATTRS:
        setattr(state, attr, [])
    if not isinstance(real_objects_snapshot, dict):
        return
    raw_objs = real_objects_snapshot.get("objects")
    if not isinstance(raw_objs, list):
        return
    for row in raw_objs:
        if not isinstance(row, dict):
            continue
        gk = _object_type_key(row.get("type") or row.get("category"))
        attr = _TYPE_TO_ATTR.get(gk)
        if not attr:
            continue
        try:
            x = int(row.get("x", 0))
            y = int(row.get("y", 0))
        except Exception:
            continue
        dw, dh = _DEFAULT_WH.get(gk, (8, 8))
        try:
            w = int(row.get("w") or row.get("width") or dw)
            h = int(row.get("h") or row.get("height") or dh)
        except Exception:
            w, h = dw, dh
        obj = _make_wm_object(wm_ns, attr, x, y, w, h)
        getattr(state, attr).append(obj)


_SHIM_METRIC_SCALAR_TYPES: Tuple[type, ...] = (int, float, bool, str)


def _shim_collect_metrics(state: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if state is None:
        return out
    for attr in (
        "obstacles_passed_cum",
        "gates_passed_cum",
        "flags_passed_cum",
        "trees_passed_cum",
        "moguls_passed_cum",
        "enemies_destroyed",
        "eggs_destroyed",
        "score",
        "lives",
        "crash_lock",
        "hold_count_left",
        "hold_count_right",
        "player_orientation",
        "player_track_x",
    ):
        try:
            v = getattr(state, attr, None)
        except Exception:
            v = None
        if isinstance(v, _SHIM_METRIC_SCALAR_TYPES) and not isinstance(v, bytes):
            out[attr] = v
    player_obj = getattr(state, "player", None)
    if player_obj is not None:
        for attr in ("has_key", "on_ladder", "on_rope", "on_conveyor"):
            try:
                v = getattr(player_obj, attr, None)
            except Exception:
                v = None
            if isinstance(v, _SHIM_METRIC_SCALAR_TYPES) and not isinstance(v, bytes):
                out[attr] = v
    return out


def get_elements_from_list_gamestate(state: Any) -> Dict[str, Any]:
    objs: List[Dict[str, Any]] = []
    px: Optional[int] = None
    py: Optional[int] = None
    for attr in _LIST_STATE_ATTRS:
        for obj in getattr(state, attr, None) or []:
            x, y, w, h = _rect_xywh(obj)
            typ = str(getattr(obj, "type", None) or attr)
            objs.append({"type": typ, "x": x, "y": y, "w": w, "h": h})
            if _object_type_key(typ) == "player":
                px, py = x, y
    return {
        "player": {"x": px, "y": py},
        "objects": objs,
        "metrics": _shim_collect_metrics(state),
    }


def render_list_gamestate_wm_png(
    state: Any,
    path: str,
    *,
    width: int = 160,
    height: int = 210,
    prog: Optional[logging.Logger] = None,
) -> bool:
    try:
        import pygame
    except ImportError as ex:
        if prog:
            prog.warning("WM list-state render: pygame unavailable (%s)", ex)
        return False
    try:
        import os

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        surf = pygame.Surface((max(1, int(width)), max(1, int(height))))
        surf.fill((0, 0, 0))
        for attr in _LIST_STATE_ATTRS:
            color = _OBJECT_COLORS.get(attr, (200, 200, 200))
            for obj in getattr(state, attr, None) or []:
                x, y, w, h = _rect_xywh(obj)
                if w > 0 and h > 0:
                    pygame.draw.rect(surf, color, pygame.Rect(x, y, w, h))
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        pygame.image.save(surf, path)
        return True
    except Exception as ex:
        if prog:
            prog.warning("WM list-state render failed path=%s err=%s", path, ex)
        return False


def patch_wm_namespace(wm_ns: Dict[str, Any], prog: logging.Logger) -> None:
    """Inject get_elements / render_wm_png when WM .py only defines init_state + step."""
    if not callable(wm_ns.get("get_elements")):

        def _ge(st: Any) -> Dict[str, Any]:
            return get_elements_from_list_gamestate(st)

        wm_ns["get_elements"] = _ge
        prog.info("wm_exec_py_compat: injected get_elements() for list-attr GameState")

    if not callable(wm_ns.get("render_wm_png")) and not callable(wm_ns.get("render_state_png")):

        def _render(st: Any, path: str) -> None:
            render_list_gamestate_wm_png(
                st,
                path,
                width=int(wm_ns.get("SCREEN_WIDTH") or 160),
                height=int(wm_ns.get("SCREEN_HEIGHT") or 210),
                prog=prog,
            )

        wm_ns["render_wm_png"] = _render
        prog.info("wm_exec_py_compat: injected render_wm_png() (MindStudio object view)")

    wm_ns.setdefault("SCREEN_WIDTH", 160)
    wm_ns.setdefault("SCREEN_HEIGHT", 210)
