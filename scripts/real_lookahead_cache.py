#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate / load cached REAL ALE K-frame branch lookahead (offline planning NSP)."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FIRE_COMMIT_K: Dict[str, int] = {
    "skiing": 16,
    "assault": 8,
    "alien": 8,
    "montezumarevenge": 8,
}

# Timesteps of REAL branch lookahead to precompute per game.
DEFAULT_CACHE_LIMITS: Dict[str, int] = {
    "montezumarevenge": 200,
    "alien": 100,
    "assault": 100,
    "skiing": 100,
}

DATA_SOURCE_DIRS = {
    "predefined": "predefined_sessions",
    "random1000": "random1000_sessions",
}


def repo_root() -> str:
    return REPO


def default_cache_limit(game: str) -> int:
    return int(DEFAULT_CACHE_LIMITS.get(game, 100))


def cache_path(
    game: str,
    data_source: str,
    *,
    level_id: str = "default",
    k: Optional[int] = None,
    limit: Optional[int] = None,
) -> str:
    k = int(k if k is not None else FIRE_COMMIT_K[game])
    lim = int(limit if limit is not None else default_cache_limit(game))
    sub = DATA_SOURCE_DIRS.get(data_source, data_source)
    return os.path.join(
        repo_root(),
        "games",
        game,
        "datasets",
        "lookahead_cache_real",
        sub,
        level_id,
        f"real_K{k}_limit{lim}.json",
    )


def _session_meta(session_path: str) -> Tuple[int, str]:
    with open(session_path, encoding="utf-8") as f:
        sess = json.load(f)
    return int(sess.get("seed", 0)), str(sess.get("level_id") or "default")


def resolve_session_path(game: str, data_source: str, level_id: str = "default") -> str:
    import sys

    sys.path.insert(0, repo_root())
    from scripts.dataset_resolve import resolve_dataset_paths

    path, _ = resolve_dataset_paths(
        f"games/{game}",
        data_source,
        level_id,
        use_frames=False,
    )
    return path


def load_transitions_for_session(session_path: str) -> List[Any]:
    import sys

    sys.path.insert(0, repo_root())
    from mindstudio.agent.mindstudio_agent import _load_session_transitions

    return _load_session_transitions(session_path)


def generate_real_lookahead_cache(
    game: str,
    transitions: Sequence[Any],
    *,
    branch_actions: Sequence[str],
    seed: int,
    level_id: str,
    k: int,
    limit: int,
    session_path: str,
    data_source: str,
    prog: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Run ALE REAL branch lookahead for timesteps 0..limit-1 (horizon-aware)."""
    from mindstudio.agent.evaluation_singlestep import _get_real_objects
    from mindstudio.subgoal_montezuma.lookahead_tables import build_real_one_step_branch_table

    from scripts.eval_offline_planning_nsp_report import load_branch_actions, uses_replay_real

    import sys

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    log = prog or logging.getLogger("real_lookahead_cache")
    actions = [str(t.action) for t in transitions]
    n_trans = min(len(transitions), limit + k)
    actions = actions[:n_trans]
    transitions = list(transitions[:n_trans])
    max_t = min(limit, len(transitions) - k)
    if max_t < 0:
        raise ValueError(f"need at least K={k} transitions, got {len(transitions)}")

    env = make(game, render_mode="none")
    steps_out: List[Dict[str, Any]] = []
    replay_real = True
    replay_pos = 0

    try:
        env.reset(level_id=level_id, seed=seed)
        try:
            env.step("NOOP")
        except Exception:
            pass
        replay_real = uses_replay_real(env=env, seed=seed)

        for t in range(max_t + 1):
            if t > 0 and t % 50 == 0:
                print(f"    cache t={t}/{max_t}", flush=True)

            primary = actions[t]
            real_objects = list(_get_real_objects(transitions[t]) or [])
            lives_fb: Optional[Any] = None
            for ob in real_objects:
                if isinstance(ob, dict) and ob.get("type") == "Player" and ob.get("lives") is not None:
                    lives_fb = ob.get("lives")
                    break

            table_actions = list(branch_actions)
            if primary not in table_actions:
                table_actions.append(primary)

            if replay_real:
                real_kw = dict(
                    noop_action="NOOP",
                    fire_commit_chain_len=k,
                    replay_seed=seed,
                    replay_level_id=level_id,
                    replay_prefix_actions=actions[:t],
                    replay_prime_noop=True,
                )
            else:
                while replay_pos < t:
                    env.step(actions[replay_pos])
                    replay_pos += 1
                real_kw = dict(noop_action="NOOP", fire_commit_chain_len=k)

            step_rec: Dict[str, Any] = {
                "t": t,
                "primary": primary,
                "table_actions": table_actions,
                "real_objects": real_objects,
                "lives": lives_fb,
            }
            try:
                real_compact, _, _, rerr, _ = build_real_one_step_branch_table(
                    env,
                    table_actions,
                    log,
                    **real_kw,
                )
            except Exception as ex:
                step_rec["real_error"] = str(ex)
                step_rec["real_compact"] = {}
                steps_out.append(step_rec)
                continue

            if rerr:
                step_rec["real_error"] = rerr
                step_rec["real_compact"] = {}
            else:
                step_rec["real_compact"] = {
                    act: ent for act, ent in real_compact.items() if isinstance(ent, dict)
                }
            steps_out.append(step_rec)
    finally:
        try:
            env.close()
        except Exception:
            pass

    return {
        "schema": "real_lookahead_cache_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "game": game,
        "data_source": data_source,
        "session_path": os.path.abspath(session_path),
        "seed": seed,
        "level_id": level_id,
        "K": k,
        "limit": limit,
        "eval_timesteps": max_t + 1,
        "branch_actions": list(branch_actions),
        "replay_mode": "reset+replay" if replay_real else "incremental_clone",
        "steps": steps_out,
    }


def save_cache(payload: Dict[str, Any], out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def load_cache(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cache_steps_by_t(cache: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for rec in cache.get("steps") or []:
        if isinstance(rec, dict) and "t" in rec:
            out[int(rec["t"])] = rec
    return out


def generate_for_game_source(
    game: str,
    data_source: str,
    *,
    level_id: str = "default",
    limit: Optional[int] = None,
    out_path: Optional[str] = None,
    force: bool = False,
    prog: Optional[logging.Logger] = None,
) -> str:
    k = FIRE_COMMIT_K[game]
    lim = int(limit if limit is not None else default_cache_limit(game))
    path = out_path or cache_path(game, data_source, level_id=level_id, k=k, limit=lim)
    if os.path.isfile(path) and not force:
        print(f"[skip] cache exists: {path}", flush=True)
        return path

    session_path = resolve_session_path(game, data_source, level_id)
    seed, lvl = _session_meta(session_path)
    if level_id != "default":
        lvl = level_id
    transitions = load_transitions_for_session(session_path)

    import sys

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    from scripts.eval_offline_planning_nsp_report import load_branch_actions

    env = make(game, render_mode="none")
    try:
        branch = load_branch_actions(game, env)
    finally:
        try:
            env.close()
        except Exception:
            pass

    print(
        f"[gen] {game} source={data_source} K={k} limit={lim} session={session_path}",
        flush=True,
    )
    payload = generate_real_lookahead_cache(
        game,
        transitions,
        branch_actions=branch,
        seed=seed,
        level_id=lvl,
        k=k,
        limit=lim,
        session_path=session_path,
        data_source=data_source,
        prog=prog,
    )
    save_cache(payload, path)
    print(f"[ok] saved {path} ({len(payload.get('steps') or [])} steps)", flush=True)
    return path
