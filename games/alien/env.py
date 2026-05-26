from __future__ import annotations

import os
import sys
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

from ..atari_ram_scalars import get_oc_ram, merge_scalars_into_mapping, read_alien_scalars
from ..core.interface import Action, GameEnv, Info, LevelId, Observation, RenderMode, State
from ..registry import register


def _ocatari_root() -> str:
    # games/alien/env.py -> games/ -> games/OC_Atari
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


class AlienEnv(GameEnv):
    """
    Atari Alien via OCAtari (RAM object extraction).

    默认 ``frameskip=3``，对齐 poe-world ``create_atari_env("Alien")``。

    State:
      {"objects": [{"type": "...", "x":..,"y":..,"w":..,"h":..}, ...], "game": "Alien"}
    Actions come from gymnasium Atari action meanings (18 actions for Alien).
    """

    game_id = "alien"

    def __init__(
        self,
        *,
        env_name: str = "Alien",
        frameskip: int = 3,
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

    def action_space(self) -> Sequence[Action]:
        if self._action_meanings:
            return tuple(self._action_meanings)
        return ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN",
                "UPRIGHT", "UPLEFT", "DOWNRIGHT", "DOWNLEFT",
                "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE",
                "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE", "DOWNLEFTFIRE")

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
        merge_scalars_into_mapping(info, read_alien_scalars(get_oc_ram(self._oc), self._oc))
        info.update({"t": self._t, "prev_state": prev})
        self._t += 1
        return self.get_state(), float(reward), terminated, truncated, info

    def get_state(self) -> State:
        if self._oc is None:
            return {}
        objs = []
        try:
            for o in getattr(self._oc, "objects", []):
                if o is None:
                    continue
                objs.append(_obj_to_dict(o))
        except Exception:
            objs = []
        state: Dict[str, Any] = {"game": "Alien", "objects": objs}
        merge_scalars_into_mapping(state, read_alien_scalars(get_oc_ram(self._oc), self._oc))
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
            warnings.warn(f"AlienEnv.render failed: {e}")
            return None

    def close(self) -> None:
        try:
            if self._oc is not None:
                self._oc.close()
        finally:
            self._oc = None


register(AlienEnv.game_id, AlienEnv)
