from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GameSpec:
    game_id: str
    prompt_language_default: str
    data_source_choices: Tuple[str, ...]
    tracked_types: Tuple[str, ...]
    eval_prefix_steps_default: int = 924


_GAME_SPECS: Dict[str, GameSpec] = {
    # Keep default behavior identical to existing montezuma runner.
    "montezumarevenge": GameSpec(
        game_id="montezumarevenge",
        prompt_language_default="en",
        data_source_choices=("llm", "random", "predefined"),
        tracked_types=("Player", "Skull", "Key"),
        eval_prefix_steps_default=924,
    ),
    # EchoRunner state currently exposes "player" directly; keep conservative tracking.
    "echorunner": GameSpec(
        game_id="echorunner",
        prompt_language_default="en",
        data_source_choices=("llm", "random", "predefined"),
        tracked_types=("Player",),
        eval_prefix_steps_default=924,
    ),
    "sokoban": GameSpec(
        game_id="sokoban",
        prompt_language_default="en",
        data_source_choices=("llm", "random", "predefined"),
        tracked_types=("Player",),
        eval_prefix_steps_default=924,
    ),
    "coinworld": GameSpec(
        game_id="coinworld",
        prompt_language_default="en",
        data_source_choices=("llm", "random", "predefined", "random1000"),
        tracked_types=("Player",),
        eval_prefix_steps_default=924,
    ),
    "alien": GameSpec(
        game_id="alien",
        prompt_language_default="en",
        data_source_choices=("predefined", "random"),
        tracked_types=("Player", "Alien", "Egg", "Pulsar"),
        eval_prefix_steps_default=500,
    ),
    "assault": GameSpec(
        game_id="assault",
        prompt_language_default="en",
        data_source_choices=("predefined", "random"),
        tracked_types=("Player", "Enemy", "EnemyMissile", "MotherShip"),
        eval_prefix_steps_default=600,
    ),
    "skiing": GameSpec(
        game_id="skiing",
        prompt_language_default="en",
        data_source_choices=("predefined", "random"),
        tracked_types=("Player", "Flag", "Tree", "Mogul"),
        eval_prefix_steps_default=500,
    ),
}


def get_game_spec(game_id: str) -> GameSpec:
    gid = str(game_id).lower()
    spec = _GAME_SPECS.get(gid)
    if spec is None:
        raise KeyError(f"unknown game spec: {game_id}. available={sorted(_GAME_SPECS.keys())}")
    return spec


def normalize_tracked_types(values: Sequence[str] | None) -> Tuple[str, ...]:
    if not values:
        return ()
    out = []
    for v in values:
        s = str(v).strip()
        if s:
            out.append(s)
    return tuple(out)


