from __future__ import annotations

import os
import sys
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

from ..atari_ram_scalars import get_oc_ram, merge_scalars_into_mapping, read_montezuma_scalars
from ..core.interface import Action, GameEnv, Info, LevelId, Observation, RenderMode, State
from ..registry import register


def _ocatari_root() -> str:
    # games/montezumarevenge/env.py -> games/ -> games/OC_Atari
    # (与 alien/assault/skiing/env.py 保持一致；原先的 poe/poe-world/OC_Atari
    #  路径不存在，会 fallback 到旧版 site-packages OCAtari，它会拒绝
    #  obs_mode=None 并抛 "No valid obs_mode was selected"。)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OC_Atari")


def _ensure_ocatari_on_path() -> None:
    p = _ocatari_root()
    if p not in sys.path:
        sys.path.insert(0, p)


def _obj_to_dict(obj: Any) -> Dict[str, Any]:
    # OCAtari GameObject 常见属性：category/xy/wh/rgb/x/y/w/h/xywh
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
    # OCAtari GameObject：dx/dy = 当前帧相对上一帧的像素位移（便于闭环评估注入速度）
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


class MontezumaRevengeEnv(GameEnv):
    """
    Atari Montezuma's Revenge via OCAtari (RAM object extraction).

    帧率：默认 ``env_name="MontezumaRevenge"`` 且 ``frameskip=3``，对齐 poe-world 的
    ``OCAtari("MontezumaRevenge", ..., frameskip=3)``。

    状态（State）以对象列表为主：
      {
        "objects": [{"type": "...", "x":..,"y":..,"w":..,"h":..}, ...],
        "game": "MontezumaRevenge"
      }
    动作空间来自 gymnasium Atari 的 action meanings（如 NOOP/UP/DOWN/LEFT/RIGHT/FIRE 等）。
    """

    game_id = "montezumarevenge"

    def __init__(
        self,
        *,
        env_name: str = "MontezumaRevenge",
        frameskip: int = 3,
        mode: str = "revised",
        hud: bool = True,
        render_mode: RenderMode = "none",
        termination_mode: Literal["gym", "poeworld"] = "gym",
        render_oc_overlay: bool = False,
    ):
        self._env_name = env_name
        self._frameskip = int(frameskip)
        self._mode = mode
        self._hud = hud
        self._render_mode = render_mode
        self._termination_mode = termination_mode
        # OCAtari：False 时 render() 不建 pygame 窗口（仅返回像素），人玩键盘需 True
        self._render_oc_overlay = bool(render_oc_overlay)
        self._oc = None
        self._action_meanings: Optional[Sequence[str]] = None
        self._t = 0

    def action_space(self) -> Sequence[Action]:
        if self._action_meanings:
            return tuple(self._action_meanings)
        # reset 前兜底：基础动作 + 左/右跳跃组合动作。
        return ("NOOP", "UP", "DOWN", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE")

    def list_levels(self) -> Sequence[LevelId]:
        # Atari 环境无 level 概念，这里统一用 default
        return ("default",)

    def reset(self, *, level_id: Optional[LevelId] = None, seed: Optional[int] = None) -> Tuple[Observation, Info]:
        _ = level_id
        _ensure_ocatari_on_path()
        try:
            from ocatari import OCAtari  # type: ignore
        except Exception as e:
            raise ModuleNotFoundError(
                "无法 import ocatari / gymnasium。你需要先安装 OCAtari 的依赖。\n"
                "建议在当前 Python 环境执行：\n"
                "  pip install gymnasium\n"
                "  pip install \"gymnasium[atari,accept-rom-license]\" ale-py\n"
                "  pip install opencv-python termcolor\n"
                "如果要 human 渲染：pip install pygame"
            ) from e

        # render_mode: OCAtari 允许 render_mode=None/"human"/"rgb_array"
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
        obs, info = self._oc.reset(seed=seed) if seed is not None else self._oc.reset()
        # action meanings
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
            "termination_mode": self._termination_mode,
        }

    def _poeworld_gameover(self) -> Optional[bool]:
        """
        对齐 poe-world 的 MontezumaRevengeStateTracker（简化版）：
        - 其 DEAD 分支里用 RAM[2] == 5 判定 GAMEOVER screen。
        这里先用该信号作为 episode terminated（最佳努力对齐）。
        """
        if self._oc is None:
            return None
        try:
            ram = self._oc.get_ram()
            if ram is None or len(ram) < 3:
                return None
            return bool(ram[2] == 5)
        except Exception:
            return None

    def _action_to_index(self, action: Action) -> int:
        if self._action_meanings:
            try:
                return list(self._action_meanings).index(str(action))
            except ValueError:
                pass
        # fallback: allow numeric string
        try:
            return int(str(action))
        except Exception as e:
            raise ValueError(f"invalid action: {action}") from e

    def step(self, action: Action):
        if self._oc is None:
            raise RuntimeError("env not reset() yet")

        prev = self.get_state()
        a = self._action_to_index(action)

        # OCAtari core.py 里 step 返回顺序是 (obs, reward, truncated, terminated, info)
        obs, reward, gym_truncated, gym_terminated, info = self._oc.step(a)
        _ = obs

        info = dict(info or {})

        poe_terminated = None
        terminated = bool(gym_terminated)
        truncated = bool(gym_truncated)
        if self._termination_mode == "poeworld":
            poe_terminated = self._poeworld_gameover()
            if poe_terminated is not None:
                terminated = bool(poe_terminated)

        info.update(
            {
                "t": self._t,
                "prev_state": prev,
                "termination_mode": self._termination_mode,
                "gym_terminated": bool(gym_terminated),
                "gym_truncated": bool(gym_truncated),
                "poe_terminated": poe_terminated,
            }
        )
        merge_scalars_into_mapping(info, read_montezuma_scalars(get_oc_ram(self._oc)))
        self._t += 1

        return self.get_state(), float(reward), bool(terminated), bool(truncated), info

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
        state: Dict[str, Any] = {"game": "MontezumaRevenge", "objects": objs}
        merge_scalars_into_mapping(state, read_montezuma_scalars(get_oc_ram(self._oc)))
        return state

    def set_state(self, state: State) -> None:
        # OCAtari 的 state restore 在当前版本不可靠（core.py _restore_state 似乎有 bug）。
        raise NotImplementedError("set_state not supported for OCAtari wrapper yet")

    def render(self, mode: RenderMode = "human") -> Optional[Any]:
        if self._oc is None:
            return None
        if mode == "none":
            return None
        try:
            return self._oc.render()
        except Exception as e:
            import warnings

            warnings.warn(f"MontezumaRevengeEnv.render 失败（若人玩无窗口请查看此错误）: {e}")
            return None

    def close(self) -> None:
        try:
            if self._oc is not None:
                self._oc.close()
        finally:
            self._oc = None


register(MontezumaRevengeEnv.game_id, MontezumaRevengeEnv)

