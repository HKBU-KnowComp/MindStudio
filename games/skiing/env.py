from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

from ..atari_ram_scalars import get_oc_ram, merge_scalars_into_mapping, read_skiing_scalars
from ..core.interface import Action, GameEnv, Info, LevelId, Observation, RenderMode, State
from ..registry import register


def _ocatari_root() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OC_Atari")


def _ensure_ocatari_on_path() -> None:
    p = _ocatari_root()
    if p not in sys.path:
        sys.path.insert(0, p)


def _obj_to_dict(obj: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    d["type"] = getattr(obj, "category", None) or obj.__class__.__name__
    x = getattr(obj, "x", None)
    y = getattr(obj, "y", None)
    w = getattr(obj, "w", None)
    h = getattr(obj, "h", None)
    if x is None or y is None:
        xy = getattr(obj, "xy", None)
        if isinstance(xy, (list, tuple)) and len(xy) == 2:
            x, y = xy
    if w is None or h is None:
        wh = getattr(obj, "wh", None)
        if isinstance(wh, (list, tuple)) and len(wh) == 2:
            w, h = wh
    if x is not None:
        d["x"] = int(x)
    if y is not None:
        d["y"] = int(y)
    if w is not None:
        d["w"] = int(w)
    if h is not None:
        d["h"] = int(h)
    rgb = getattr(obj, "rgb", None)
    if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
        d["rgb"] = [int(rgb[0]), int(rgb[1]), int(rgb[2])]
    try:
        dx = getattr(obj, "dx", None)
        if dx is not None:
            d["dx"] = int(dx)
    except Exception:
        pass
    try:
        dy = getattr(obj, "dy", None)
        if dy is not None:
            d["dy"] = int(dy)
    except Exception:
        pass
    return d


class SkiingEnv(GameEnv):
    """
    Atari Skiing via OCAtari (RAM object extraction).

    默认 ``frameskip=1``，对齐 poe-world ``create_atari_env("Skiing")``。

    State:
      {"objects": [...], "game": "Skiing",
       "player_orientation": int, "player_track_x": int,
       "obstacles_passed_cum": int, "gates_passed_cum": int}
    Actions: NOOP, RIGHT, LEFT (3 actions).

    本环境额外追踪 **障碍物穿越数**（obstacles_passed_cum）与 **门数**
    （gates_passed_cum），作为正向奖励代理 —— 原始 ALE reward 始终为
    负（time penalty），无法判断真实进展。

    OCAtari 几何：Player 渲染 y 固定 ≈ 40；Flag/Tree/Mogul 起初出现在
    屏幕底部（y ≈ 170），随玩家下降在屏幕坐标里 **向上滚动**（y
    单调减小），y < 27 时离开 OCAtari 物体列表。判定：上一拍可见的
    Flag/Tree/Mogul，最后位置已在玩家上方（py <= player.y + 5），且在
    当前拍消失（无相同类型在更小 y 的匹配），即视为玩家从其上方滑过，
    计入 obstacles_passed_cum。Flag 成对出现，故 gates_passed_cum =
    flags_passed_cum // 2。
    """

    game_id = "skiing"

    _PLAYER_SCREEN_Y = 40
    _OBSTACLE_TYPES = ("Flag", "Tree", "Mogul")

    def __init__(
        self,
        *,
        env_name: str = "Skiing",
        frameskip: int = 1,
        mode: str = "revised",
        hud: bool = True,
        render_mode: RenderMode = "none",
        render_oc_overlay: bool = False,
    ):
        self._env_name = env_name
        self._frameskip = int(frameskip)
        self._mode = mode
        self._hud = hud
        self._render_mode = render_mode
        self._render_oc_overlay = bool(render_oc_overlay)
        self._oc = None
        self._action_meanings: Optional[Sequence[str]] = None
        self._t = 0
        self._prev_obstacles: list[tuple[str, int, int]] = []
        self._obstacles_passed_cum: int = 0
        self._gates_passed_cum: int = 0
        self._flags_passed_cum: int = 0
        self._trees_passed_cum: int = 0
        self._moguls_passed_cum: int = 0

    def action_space(self) -> Sequence[Action]:
        if self._action_meanings:
            return tuple(self._action_meanings)
        return ("NOOP", "RIGHT", "LEFT")

    def list_levels(self) -> Sequence[LevelId]:
        return ("default",)

    def reset(self, *, level_id: Optional[LevelId] = None, seed: Optional[int] = None) -> Tuple[Observation, Info]:
        _ = level_id
        _ensure_ocatari_on_path()
        try:
            from ocatari import OCAtari  # type: ignore
        except Exception as e:
            raise ModuleNotFoundError(
                "Cannot import ocatari / gymnasium. Install with:\n"
                "  pip install gymnasium\n"
                "  pip install \"gymnasium[atari,accept-rom-license]\" ale-py\n"
                "  pip install opencv-python termcolor"
            ) from e

        rm = None
        if self._render_mode == "human":
            rm = "human"
        elif self._render_mode == "rgb_array":
            rm = "rgb_array"

        self._oc = OCAtari(
            self._env_name,
            mode=self._mode,
            hud=self._hud,
            obs_mode=None,
            render_mode=rm,
            render_oc_overlay=self._render_oc_overlay,
            frameskip=self._frameskip,
        )
        self._oc.reset(seed=seed) if seed is not None else self._oc.reset()
        try:
            self._action_meanings = tuple(self._oc.get_action_meanings())
        except Exception:
            self._action_meanings = None

        self._t = 0
        self._prev_obstacles = []
        self._obstacles_passed_cum = 0
        self._gates_passed_cum = 0
        self._flags_passed_cum = 0
        self._trees_passed_cum = 0
        self._moguls_passed_cum = 0
        return self.get_state(), {
            "seed": seed,
            "level_id": "default",
            "env_name": self._env_name,
            "frameskip": self._frameskip,
        }

    def _action_to_index(self, action: Action) -> int:
        if self._action_meanings:
            try:
                return list(self._action_meanings).index(str(action))
            except ValueError:
                pass
        try:
            return int(str(action))
        except Exception as e:
            raise ValueError(f"invalid action: {action}") from e

    def step(self, action: Action):
        if self._oc is None:
            raise RuntimeError("env not reset() yet")

        prev = self.get_state()
        a = self._action_to_index(action)
        obs, reward, gym_truncated, gym_terminated, info = self._oc.step(a)
        _ = obs

        info = dict(info or {})
        terminated = bool(gym_terminated)
        truncated = bool(gym_truncated)

        delta = self._update_obstacle_counters()
        ram_progress = self._read_ram_progress()
        info.update({
            "t": self._t,
            "prev_state": prev,
            "obstacles_passed_cum": self._obstacles_passed_cum,
            "obstacles_passed_delta": delta["total"],
            "gates_passed_cum": self._gates_passed_cum,
            "flags_passed_cum": self._flags_passed_cum,
            "trees_passed_cum": self._trees_passed_cum,
            "moguls_passed_cum": self._moguls_passed_cum,
        })
        for k, v in ram_progress.items():
            if v is not None:
                info[k] = v
        self._t += 1
        return self.get_state(), float(reward), terminated, truncated, info

    def _collect_obstacles(self) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        try:
            for o in getattr(self._oc, "objects", []) or []:
                if o is None:
                    continue
                t = getattr(o, "category", None) or o.__class__.__name__
                if t not in self._OBSTACLE_TYPES:
                    continue
                x = getattr(o, "x", None)
                y = getattr(o, "y", None)
                if x is None or y is None:
                    xy = getattr(o, "xy", None)
                    if isinstance(xy, (list, tuple)) and len(xy) == 2:
                        x, y = xy
                if x is None or y is None:
                    continue
                out.append((str(t), int(x), int(y)))
        except Exception:
            return []
        return out

    def _update_obstacle_counters(self) -> Dict[str, int]:
        cur = self._collect_obstacles()
        unmatched = list(range(len(cur)))
        passed_by_type = {"Flag": 0, "Tree": 0, "Mogul": 0}
        for (pt, px, py) in self._prev_obstacles:
            best = -1
            best_d = 1 << 30
            for i in unmatched:
                ct, cx, cy = cur[i]
                if ct != pt:
                    continue
                if cy > py + 4:
                    continue
                d = abs(cx - px) + abs(cy - py)
                if d < best_d:
                    best_d = d
                    best = i
            if best >= 0 and best_d <= 24:
                unmatched.remove(best)
            else:
                if py <= self._PLAYER_SCREEN_Y + 5 and pt in passed_by_type:
                    passed_by_type[pt] += 1
        self._flags_passed_cum += passed_by_type["Flag"]
        self._trees_passed_cum += passed_by_type["Tree"]
        self._moguls_passed_cum += passed_by_type["Mogul"]
        total_delta = sum(passed_by_type.values())
        self._obstacles_passed_cum += total_delta
        self._gates_passed_cum = self._flags_passed_cum // 2
        self._prev_obstacles = cur
        return {"total": total_delta, **passed_by_type}

    def _read_ram_progress(self) -> Dict[str, Any]:
        """RAM-level progress signals (gates_remaining, downhill_speed, etc.)."""
        return read_skiing_scalars(get_oc_ram(self._oc))

    def get_state(self) -> State:
        if self._oc is None:
            return {}
        objs = []
        player_orientation: Optional[int] = None
        player_track_x: Optional[int] = None
        try:
            for o in getattr(self._oc, "objects", []) or []:
                if o is None:
                    continue
                d = _obj_to_dict(o)
                if d.get("type") == "Player":
                    try:
                        ori = getattr(o, "orientation", None)
                        if ori is not None:
                            player_orientation = int(ori)
                            d["orientation"] = player_orientation
                    except Exception:
                        pass
                    try:
                        if d.get("x") is not None:
                            player_track_x = int(d["x"])
                    except Exception:
                        pass
                objs.append(d)
        except Exception:
            objs = []
        state: Dict[str, Any] = {"game": "Skiing", "objects": objs}
        if player_orientation is not None:
            state["player_orientation"] = player_orientation
        if player_track_x is not None:
            state["player_track_x"] = player_track_x
        state["obstacles_passed_cum"] = self._obstacles_passed_cum
        state["gates_passed_cum"] = self._gates_passed_cum
        ram_progress = self._read_ram_progress()
        for k, v in ram_progress.items():
            if v is not None:
                state[k] = v
        return state

    def set_state(self, state: State) -> None:
        raise NotImplementedError("set_state not supported for OCAtari wrapper yet")

    def render(self, mode: RenderMode = "human") -> Optional[Any]:
        if self._oc is None or mode == "none":
            return None
        try:
            return self._oc.render()
        except Exception as e:
            import warnings
            warnings.warn(f"SkiingEnv.render failed: {e}")
            return None

    def close(self) -> None:
        try:
            if self._oc is not None:
                self._oc.close()
        finally:
            self._oc = None


register(SkiingEnv.game_id, SkiingEnv)
