from __future__ import annotations

from typing import Dict, Optional, Type

from .core.interface import GameEnv


_REGISTRY: Dict[str, Type[GameEnv]] = {}


def register(game_id: str, env_cls: Type[GameEnv]) -> None:
    if game_id in _REGISTRY and _REGISTRY[game_id] is not env_cls:
        raise ValueError(f"game_id already registered: {game_id} -> {_REGISTRY[game_id]}")
    _REGISTRY[game_id] = env_cls


def available_games() -> Dict[str, Type[GameEnv]]:
    return dict(_REGISTRY)


def make(game_id: str, **kwargs) -> GameEnv:
    if game_id not in _REGISTRY:
        raise KeyError(f"unknown game_id: {game_id}. available={sorted(_REGISTRY.keys())}")
    return _REGISTRY[game_id](**kwargs)  # type: ignore[misc]


def _auto_import_games() -> None:
    """
    轻量自动注册（避免 import 全量 resources）。
    mindstudio2 精简包仅包含四款 Atari 游戏；完整 mindstudio 另有 sokoban/coinworld/echorunner 等。
    """

    from .montezumarevenge.env import MontezumaRevengeEnv  # noqa: F401
    from .alien.env import AlienEnv  # noqa: F401
    from .assault.env import AssaultEnv  # noqa: F401
    from .skiing.env import SkiingEnv  # noqa: F401


_auto_import_games()

