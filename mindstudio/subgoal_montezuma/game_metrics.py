"""各游戏规划 run 的物体级胜负判定与 success_metrics 汇总。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

GAME_SUCCESS_CONFIG: Dict[str, Dict[str, Any]] = {
    "montezumarevenge": {
        "metric_name": "subgoals_completed",
        "max_steps": 500,
        "win_condition": "key_vanished",
    },
    "assault": {
        "metric_name": "assault_score",
        "max_steps": 300,
        "win_condition": "score_at_least_21",
    },
    "alien": {
        "metric_name": "egg_destruction_ratio",
        "max_steps": 300,
        "win_condition": "all_eggs_destroyed",
    },
    "skiing": {
        "metric_name": "gates_passed_ram",
        "max_steps": 200,
        "win_condition": "gates_passed_ram_at_least_1",
    },
}

OBJECT_WIN_GAMES = frozenset({"alien", "assault", "skiing"})

SKIING_WIN_GATES_THRESHOLD = 1

# Assault 敌机逐个出现，开局快照里 Enemy 数量不可靠；胜利/比率分母固定为 3。
ASSAULT_TARGET_ENEMY_COUNT = 3


def normalize_game_key(game: str) -> str:
    return game.lower().replace(" ", "").replace("'", "").replace("-", "")


def is_montezuma_game(game_key: str) -> bool:
    """是否 Montezuma's Revenge（启用几何 subgoal / hint / recovery 等专用逻辑）。"""
    gk = normalize_game_key(game_key)
    return gk == "montezumarevenge" or gk.startswith("montezuma")


def uses_object_win_metrics(game_key: str) -> bool:
    return game_key in OBJECT_WIN_GAMES


def _object_type_key(raw: Any) -> str:
    return str(raw or "").strip().lower().replace("_", "").replace(" ", "")


def count_objects_by_types(objects_snap: Dict[str, Any], *type_names: str) -> int:
    """统计 objects 列表中 type 匹配的数量（大小写/下划线不敏感）。"""
    targets = {_object_type_key(t) for t in type_names}
    raw_objs = objects_snap.get("objects") if isinstance(objects_snap, dict) else None
    if not isinstance(raw_objs, list):
        return 0
    n = 0
    for o in raw_objs:
        if not isinstance(o, dict):
            continue
        if _object_type_key(o.get("type") or o.get("category")) in targets:
            n += 1
    return n


@dataclass
class GameEpisodeMetrics:
    """一局真机执行中按游戏维护的计数（从 OCAtari 物体快照推导）。"""

    game_key: str
    initial_egg_count: int = 0
    eggs_remaining: int = 0
    eggs_destroyed: int = 0
    initial_enemy_count: int = 0
    enemies_remaining: int = 0
    enemies_destroyed: int = 0
    total_reward_accumulated: float = 0.0
    obstacles_passed_cum: int = 0
    gates_passed_cum: int = 0
    flags_passed_cum: int = 0
    trees_passed_cum: int = 0
    moguls_passed_cum: int = 0
    gates_passed_ram: int = 0
    gates_remaining: int = 20
    downhill_speed: int = 0

    def egg_destruction_ratio(self) -> float:
        if self.initial_egg_count <= 0:
            return 0.0
        return round(min(1.0, self.eggs_destroyed / self.initial_egg_count), 4)

    def to_extra_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "reward_source": "env_step_sum",
            "reward_note": "total_reward 来自每步 env.step() 返回值累加，不在 get_state() 中。",
        }
        if self.game_key == "alien":
            d.update(
                {
                    "initial_egg_count": self.initial_egg_count,
                    "eggs_remaining": self.eggs_remaining,
                    "eggs_destroyed": self.eggs_destroyed,
                    "egg_destruction_ratio": self.egg_destruction_ratio(),
                }
            )
        elif self.game_key == "assault":
            target = ASSAULT_TARGET_ENEMY_COUNT
            d.update(
                {
                    "assault_target_enemy_count": target,
                    "initial_enemy_count": target,
                    "enemies_remaining_on_screen": self.enemies_remaining,
                    "enemies_destroyed": min(self.enemies_destroyed, target),
                    "enemies_destroyed_ratio": round(
                        min(1.0, self.enemies_destroyed / target), 4
                    ),
                    "initial_enemy_count_note": "固定为 3（敌机逐个出现，不用开局快照计数）",
                }
            )
        elif self.game_key == "skiing":
            d.update(
                {
                    "total_reward_from_steps": round(self.total_reward_accumulated, 4),
                    "gates_passed_ram": self.gates_passed_ram,
                    "gates_remaining": self.gates_remaining,
                    "downhill_speed": self.downhill_speed,
                    "obstacles_passed_cum": self.obstacles_passed_cum,
                    "gates_passed_cum": self.gates_passed_cum,
                    "flags_passed_cum": self.flags_passed_cum,
                    "trees_passed_cum": self.trees_passed_cum,
                    "moguls_passed_cum": self.moguls_passed_cum,
                    "gates_passed_note": (
                        "Primary success metric: gates_passed_ram = 20 - gates_remaining "
                        "(RAM[107] BCD slalom counter; camera-independent)."
                    ),
                }
            )
        return d


def init_episode_metrics(game: str, initial_objects_snap: Dict[str, Any]) -> GameEpisodeMetrics:
    gk = normalize_game_key(game)
    m = GameEpisodeMetrics(game_key=gk)
    if gk == "alien":
        n = count_objects_by_types(initial_objects_snap, "egg")
        m.initial_egg_count = n
        m.eggs_remaining = n
        m.eggs_destroyed = 0
    elif gk == "assault":
        m.initial_enemy_count = ASSAULT_TARGET_ENEMY_COUNT
        m.enemies_remaining = count_objects_by_types(initial_objects_snap, "enemy")
        m.enemies_destroyed = 0
    return m


def update_episode_metrics_from_env(metrics: GameEpisodeMetrics, objects_snap: Dict[str, Any]) -> None:
    gk = metrics.game_key
    if gk == "alien":
        prev_remaining = metrics.eggs_remaining
        cur = count_objects_by_types(objects_snap, "egg")
        metrics.eggs_remaining = cur
        if metrics.initial_egg_count > 0:
            destroyed_now = max(0, metrics.initial_egg_count - cur)
            metrics.eggs_destroyed = max(metrics.eggs_destroyed, destroyed_now)
        elif prev_remaining == 0 and cur > 0:
            metrics.initial_egg_count = cur
            metrics.eggs_remaining = cur
    elif gk == "assault":
        # NOTE: net-count drops misses kills that coincide with respawns within a single
        # observation window. The reliable signal is the ALE score itself, which only
        # increments on enemy hits. We expose enemies_remaining for context but use score
        # for the success metric (see compute_success_metrics).
        prev = metrics.enemies_remaining
        cur = count_objects_by_types(objects_snap, "enemy")
        metrics.enemies_remaining = cur
        if prev > cur:
            metrics.enemies_destroyed = metrics.enemies_destroyed + (prev - cur)
    elif gk == "skiing":
        snap = objects_snap if isinstance(objects_snap, dict) else {}
        for src_key, dst_attr in (
            ("gates_passed_ram", "gates_passed_ram"),
            ("obstacles_passed_cum", "obstacles_passed_cum"),
            ("gates_passed_cum", "gates_passed_cum"),
            ("flags_passed_cum", "flags_passed_cum"),
            ("trees_passed_cum", "trees_passed_cum"),
            ("moguls_passed_cum", "moguls_passed_cum"),
        ):
            v = snap.get(src_key)
            if isinstance(v, (int, float)):
                cur = int(v)
                prev = int(getattr(metrics, dst_attr, 0) or 0)
                if cur > prev:
                    setattr(metrics, dst_attr, cur)
        for src_key, dst_attr in (("gates_remaining", "gates_remaining"), ("downhill_speed", "downhill_speed")):
            v = snap.get(src_key)
            if isinstance(v, (int, float)):
                setattr(metrics, dst_attr, int(v))


def check_episode_win(metrics: GameEpisodeMetrics) -> Optional[str]:
    """满足游戏胜利条件时返回 execution_exit_reason 字符串。"""
    if metrics.game_key == "alien":
        if metrics.initial_egg_count > 0 and metrics.eggs_remaining <= 0:
            return "all_eggs_destroyed"
    elif metrics.game_key == "assault":
        # Win if at least one enemy was destroyed (score increment >= 21, standard Assault
        # per-kill points). We use cumulative ALE score (= total_reward_accumulated) since
        # respawn-coincident kills are missed by the net-drop counter.
        if metrics.total_reward_accumulated >= 21:
            return "score_at_least_21"
    elif metrics.game_key == "skiing":
        if metrics.gates_passed_ram >= SKIING_WIN_GATES_THRESHOLD:
            return "gates_passed_ram_at_least_1"
    return None


def compute_success_metrics(
    game: str,
    geom_subgoal_completed_max: int,
    total_reward: float,
    death_count: int,
    committed_steps: int,
    *,
    episode: Optional[GameEpisodeMetrics] = None,
    execution_success: bool = False,
) -> Dict[str, Any]:
    """Return a standardized success_metrics dict for inclusion in the summary JSON."""
    game_key = normalize_game_key(game)
    cfg = GAME_SUCCESS_CONFIG.get(game_key, {})
    metric_name = cfg.get("metric_name", "total_reward")
    max_steps = cfg.get("max_steps", 500)
    win_condition = cfg.get("win_condition", "")

    if episode is not None:
        episode.total_reward_accumulated = float(total_reward)

    if game_key == "montezumarevenge":
        metric_value = geom_subgoal_completed_max
    elif game_key == "alien" and episode is not None:
        metric_value = episode.egg_destruction_ratio()
    elif game_key == "assault" and episode is not None:
        # Use cumulative ALE score as the success metric. Atari Assault only awards
        # score on enemy hits, so score is proportional to kills. The previous
        # `enemies_destroyed` counter (net-count drops capped at 3) missed kills that
        # coincided with respawns and capped too low. Score is the canonical RAM-backed
        # signal and matches what the game itself counts.
        metric_value = round(float(total_reward), 4)
    elif game_key == "skiing" and episode is not None:
        metric_value = episode.gates_passed_ram
    else:
        metric_value = round(total_reward, 4)

    out: Dict[str, Any] = {
        "game": game_key,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "total_reward": round(total_reward, 4),
        "death_count": death_count,
        "committed_steps": committed_steps,
        "max_steps_budget": max_steps,
        "steps_within_budget": committed_steps <= max_steps,
        "win_condition": win_condition,
        "execution_success": execution_success,
    }
    if episode is not None:
        out.update(episode.to_extra_dict())
    elif game_key == "skiing":
        out["reward_source"] = "env_step_sum"
        out["reward_note"] = "total_reward 来自每步 env.step() 返回值累加，不在 get_state() 中。"
    return out
