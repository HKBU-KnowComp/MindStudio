"""Per-game startup warmup before planner loop (bootstrap actions, not counted as committed steps)."""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence, Tuple

from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
from mindstudio.subgoal_montezuma.game_metrics import normalize_game_key

_ASSAULT_MIN_WARMUP_STEPS = 8
_ASSAULT_MAX_WARMUP_STEPS = 180
_ASSAULT_PLAYER_MIN_Y = 165
_ASSAULT_BOTTOM_PIXEL_THRESHOLD = 800
_ASSAULT_STABLE_FRAMES = 2


def _bottom_band_nonblack_count(env: Any) -> int:
    try:
        import numpy as np

        frame = rpe._grab_rgb_from_env(env)
        if frame is None:
            return 0
        arr = np.asarray(frame)
        if arr.ndim != 3:
            return 0
        rgb = arr[:, :, :3] if arr.shape[-1] >= 3 else arr
        h = rgb.shape[0]
        band = rgb[int(h * 0.68) :, :, :]
        return int(np.count_nonzero(band > 10))
    except Exception:
        return 0


def assault_player_ready(env: Any) -> Tuple[bool, str]:
    """
    Assault：底部绿线 + 玩家炮艇出现在屏幕下方（OCAtari Player 在 y≈178）。
    返回 (是否就绪, 诊断字符串)。
    """
    snap = rpe._compact_real_env_state(env)
    px = snap.get("player_xy")
    if not (isinstance(px, list) and len(px) >= 2):
        return False, "no_player_xy"
    try:
        y = int(px[1])
    except Exception:
        return False, "bad_player_xy"
    if y < _ASSAULT_PLAYER_MIN_Y:
        return False, f"player_y_too_high y={y}"
    band_n = _bottom_band_nonblack_count(env)
    if band_n < _ASSAULT_BOTTOM_PIXEL_THRESHOLD:
        return False, f"bottom_band_sparse n={band_n}"
    objs = []
    gs = getattr(env, "get_state", None)
    if callable(gs):
        try:
            st = gs()
            if isinstance(st, dict):
                objs = st.get("objects") or []
        except Exception:
            pass
    has_player_obj = any(
        isinstance(o, dict) and str(o.get("type") or "").lower() == "player" for o in objs
    )
    if not has_player_obj:
        return False, "no_player_object"
    return True, f"ok y={y} band={band_n}"


def run_assault_start_warmup(
    env: Any,
    noop_action: str,
    prog: logging.Logger,
    *,
    max_steps: int = _ASSAULT_MAX_WARMUP_STEPS,
    min_steps: int = _ASSAULT_MIN_WARMUP_STEPS,
    stable_frames: int = _ASSAULT_STABLE_FRAMES,
) -> List[str]:
    """NOOP 推进直至小飞船就绪，返回 bootstrap 动作列表（不计入 committed / real_history）。"""
    actions: List[str] = []
    ready_streak = 0
    for i in range(max(1, int(max_steps))):
        actions.append(noop_action)
        try:
            env.step(noop_action)
        except Exception as ex:
            prog.warning("assault_start_warmup: step failed at %s: %s", i, ex)
            break
        ok, diag = assault_player_ready(env)
        if ok and len(actions) >= max(1, int(min_steps)):
            ready_streak += 1
            if ready_streak >= max(1, int(stable_frames)):
                prog.info(
                    "assault_start_warmup: player ship ready after %s NOOP(s) (%s)",
                    len(actions),
                    diag,
                )
                return actions
        else:
            ready_streak = 0
        if i < 5 or (i + 1) % 20 == 0:
            prog.info("assault_start_warmup: step %s not ready (%s)", i + 1, diag)
    ok, diag = assault_player_ready(env)
    prog.warning(
        "assault_start_warmup: max_steps=%s reached; ready=%s (%s); proceeding anyway",
        max_steps,
        ok,
        diag,
    )
    return actions


def run_game_start_warmup(
    env: Any,
    game_key: str,
    noop_action: str,
    prog: logging.Logger,
) -> List[str]:
    """按游戏执行开局暖机；无规则时返回空列表。"""
    gk = normalize_game_key(game_key)
    if gk == "assault":
        return run_assault_start_warmup(env, noop_action, prog)
    return []


def replay_prefix_for_session(bootstrap_actions: Sequence[str], real_history: Sequence[str]) -> List[str]:
    """REAL 前瞻 reset+重放用的完整前缀（暖机 + 已提交）。"""
    return list(bootstrap_actions) + list(real_history)
