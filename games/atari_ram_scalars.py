"""Shared OCAtari / ALE RAM scalar extraction for MindStudio game env wrappers."""
from __future__ import annotations

from typing import Any, Dict, Optional

# Keys that belong to the object-list state, not progress scalars.
RESERVED_STATE_KEYS = frozenset({"game", "objects", "player", "boxes", "targets"})

SKIING_INITIAL_GATES = 20


def _convert_number(b: int) -> int:
    try:
        from ocatari.ram._helper_methods import _convert_number as oc_convert  # type: ignore

        return int(oc_convert(int(b)))
    except Exception:
        return int((int(b) >> 4) * 10 + (int(b) & 0x0F))


def get_oc_ram(oc: Any) -> Optional[Any]:
    if oc is None:
        return None
    ram = None
    try:
        ram = oc.get_ram()
    except Exception:
        ram = None
    if ram is None:
        try:
            ram = oc._env.unwrapped.ale.getRAM()  # type: ignore[attr-defined]
        except Exception:
            ram = None
    return ram


def _safe_int(ram: Any, idx: int) -> Optional[int]:
    try:
        return int(ram[idx])
    except Exception:
        return None


def _bcd_score(ram: Any, i0: int, i1: int, i2: int) -> Optional[int]:
    try:
        return (
            _convert_number(int(ram[i0])) * 10000
            + _convert_number(int(ram[i1])) * 100
            + _convert_number(int(ram[i2]))
        )
    except Exception:
        return None


def read_assault_scalars(ram: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ram is None:
        return out
    score = _bcd_score(ram, 0, 1, 2)
    if score is not None:
        out["score"] = score
    lives = _safe_int(ram, 101)
    if lives is not None:
        out["lives"] = lives
    player_x = _safe_int(ram, 16)
    if player_x is not None:
        out["player_x_ram"] = player_x
    health = _safe_int(ram, 28)
    if health is not None:
        out["health"] = health
    return out


def read_alien_scalars(ram: Any, oc: Any = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ram is not None:
        px = _safe_int(ram, 32)
        if px is not None:
            out["player_x_ram"] = px
        py = _safe_int(ram, 34)
        if py is not None:
            out["player_y_ram"] = py
        ex = _safe_int(ram, 33)
        if ex is not None:
            out["enemy_x_ram"] = ex
        ey = _safe_int(ram, 35)
        if ey is not None:
            out["enemy_y_ram"] = ey
    if oc is not None:
        try:
            lives = oc.lives()
            if lives is not None:
                out["lives"] = int(lives)
        except Exception:
            pass
    return out


def read_skiing_scalars(ram: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ram is None:
        return out
    try:
        gates_remaining = int(_convert_number(int(ram[107])))
        out["gates_remaining"] = gates_remaining
        out["gates_passed_ram"] = max(0, SKIING_INITIAL_GATES - gates_remaining)
    except Exception:
        pass
    for key, idx in (("downhill_speed", 14), ("downhill_speed_alt", 20), ("player_track_x_ram", 25), ("player_orientation_ram", 15)):
        v = _safe_int(ram, idx)
        if v is not None:
            out[key] = v
    try:
        out["time_minutes"] = _convert_number(int(ram[104]))
        out["time_seconds"] = _convert_number(int(ram[105]))
        out["time_millis"] = _convert_number(int(ram[106]))
    except Exception:
        pass
    return out


def read_montezuma_scalars(ram: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ram is None:
        return out
    restart_fsm = _safe_int(ram, 2)
    if restart_fsm is not None:
        out["restart_fsm"] = restart_fsm
        out["gameover_screen"] = bool(restart_fsm == 5)
    lives = _safe_int(ram, 112)
    if lives is not None:
        out["lives_ram"] = lives
    score = _bcd_score(ram, 19, 20, 21)
    if score is not None:
        out["score"] = score
    return out


def read_game_scalars(game: str, ram: Any, oc: Any = None) -> Dict[str, Any]:
    g = (game or "").lower().replace(" ", "").replace("'", "").replace("-", "")
    if "assault" in g:
        return read_assault_scalars(ram)
    if "alien" in g:
        return read_alien_scalars(ram, oc)
    if "ski" in g:
        return read_skiing_scalars(ram)
    if "montezuma" in g:
        return read_montezuma_scalars(ram)
    return {}


def merge_scalars_into_mapping(mapping: Dict[str, Any], scalars: Dict[str, Any]) -> None:
    for k, v in scalars.items():
        if v is not None:
            mapping[k] = v


def extract_state_scalars(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        if k in RESERVED_STATE_KEYS:
            continue
        if v is None:
            continue
        if isinstance(v, (int, float, str, bool)):
            out[k] = v
        elif isinstance(v, dict) and len(v) <= 12:
            out[k] = v
    return out
