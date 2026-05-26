from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

GameId = str
LevelId = str
Action = str
State = Dict[str, Any]
Observation = Dict[str, Any]
Info = Dict[str, Any]

RenderMode = Literal["human", "rgb_array", "none"]


@dataclass(frozen=True)
class StepTransition:
    """
    统一的“状态转移”记录，用于写入 session/episode 数据集。

    约定：state/next_state 均为可 JSON 序列化的 dict（允许 game-specific keys）。
    """

    t: int
    action: Action
    state: State
    next_state: State
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    events: List[str] = field(default_factory=list)
    info: Info = field(default_factory=dict)


class GameEnv(Protocol):
    """
    统一游戏接口（面向“同一个采集器/模拟器生成器”）。

    - reset/step 参考 gymnasium 风格，但不强制依赖 gymnasium。
    - get_state/set_state 用于世界模型/模拟器评估时做状态注入与回放。
    """

    game_id: GameId

    def action_space(self) -> Sequence[Action]: ...

    def list_levels(self) -> Sequence[LevelId]: ...

    def reset(
        self,
        *,
        level_id: Optional[LevelId] = None,
        seed: Optional[int] = None,
    ) -> Tuple[Observation, Info]: ...

    def step(
        self, action: Action
    ) -> Tuple[Observation, float, bool, bool, Info]: ...

    def get_state(self) -> State: ...

    def set_state(self, state: State) -> None: ...

    def render(self, mode: RenderMode = "human") -> Optional[Any]: ...

    def close(self) -> None: ...

