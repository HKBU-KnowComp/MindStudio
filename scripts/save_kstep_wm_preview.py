#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Save two K-step WM preview PNGs (entropy_wm + firstN_wm) at one train timestep.

Uses the same planning branch table as eval_kstep_exact_nsp_on_train.py, but only
one t — finishes in seconds/minutes, not a full-train sweep.

Usage:
  python3 scripts/save_kstep_wm_preview.py --games montezumarevenge --t 100
  python3 scripts/save_kstep_wm_preview.py --t 200
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V5_BASELINE_RUNS = {
    "skiing": "20260523_122358_3a107c6a",
    "assault": "20260523_160504_bf7798b9",
    "alien": "20260523_161552_5d80c8a3",
    "montezumarevenge": "20260523_162556_c70306c3",
}
V5_FIRSTN_RUNS = {
    "skiing": "20260524_023232_a6ba416f",
    "assault": "20260524_023632_9312eaa9",
    "alien": "20260524_024310_332e3440",
    "montezumarevenge": "20260524_025342_0fa74539",
}
FIRE_COMMIT_K = {"skiing": 16, "assault": 8, "alien": 8, "montezumarevenge": 8}


def repo_root() -> str:
    return REPO


def session_meta(session_path: str) -> Dict[str, Any]:
    with open(session_path, encoding="utf-8") as f:
        s = json.load(f)
    return {"seed": s.get("seed", 0), "level_id": s.get("level_id", "default")}


def session_path_from_trace(run_dir: str) -> Optional[str]:
    p = os.path.join(run_dir, "trace.jsonl")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("kind") == "run_start":
                sp = ((ev.get("payload") or {}).get("config") or {}).get("session_path")
                if sp and os.path.isfile(sp):
                    return sp
    return None


def load_wm_ns(run_dir: str) -> Dict[str, Any]:
    from mindstudio.agent.evaluation import _safe_exec_wm

    with open(os.path.join(run_dir, "artifacts", "wm", "selected.py"), encoding="utf-8") as f:
        ns = _safe_exec_wm(f.read())
    if ns is None or not callable(ns.get("init_state")) or not callable(ns.get("step")):
        raise RuntimeError(f"bad WM: {run_dir}")
    return ns


def position_env(
    env: Any,
    *,
    game: str,
    actions: list[str],
    t: int,
    seed: int,
    level_id: str,
    prog: logging.Logger,
) -> None:
    """Advance env to committed state before action at t (montezuma: step; v4: reset+replay)."""
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        ale_snapshot_restore_reliable,
        montezuma_ale,
        replay_real_env_checkpoint,
    )

    ale = montezuma_ale(env)
    if ale is not None and ale_snapshot_restore_reliable(ale):
        env.reset(level_id=level_id, seed=seed)
        try:
            env.step("NOOP")
        except Exception:
            pass
        for i in range(t):
            env.step(actions[i])
        return

    replay_real_env_checkpoint(
        env,
        seed=seed,
        level_id=level_id,
        noop_action="NOOP",
        prefix_actions=actions[:t],
        prime_noop=True,
        prog=prog,
    )


def _safe_render_wm_png(wm_ns: Dict[str, Any], state: Any, path: str, prog: logging.Logger) -> bool:
    """Render WM state; patch common lives list/count mismatch before draw."""
    from mindstudio.subgoal_montezuma.wm_preview_png import save_exec_py_wm_state_to_png

    if hasattr(state, "lives") and hasattr(state, "lives_count"):
        try:
            n = len(state.lives)
            if state.lives_count > n:
                state.lives_count = n
        except Exception:
            pass
    return save_exec_py_wm_state_to_png(wm_ns=wm_ns, state=state, path=path, prog=prog)


def save_previews(
    game: str,
    *,
    t: int,
    out_dir: str,
    seed: int,
    level_id: str,
    transitions: list[Any],
    wm_entropy: Dict[str, Any],
    wm_firstn: Dict[str, Any],
    prog: logging.Logger,
) -> Dict[str, str]:
    from mindstudio.agent.evaluation_singlestep import _get_real_objects
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        build_wm_one_step_branch_table,
        micro_actions_for_branch_preview,
    )
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    k = FIRE_COMMIT_K[game]
    if t + k > len(transitions):
        raise ValueError(f"t={t} needs horizon K={k}, train len={len(transitions)}")

    actions = [str(tr.action) for tr in transitions]
    primary = actions[t]
    real_snap = {"objects": list(_get_real_objects(transitions[t]) or [])}
    lives_fb: Dict[str, Any] = {}
    for ob in real_snap.get("objects") or []:
        if isinstance(ob, dict) and ob.get("type") == "Player" and ob.get("lives") is not None:
            lives_fb["lives"] = ob.get("lives")
            break

    game_dir = os.path.join(out_dir, game)
    os.makedirs(game_dir, exist_ok=True)

    env = make(game, render_mode="none")
    saved: Dict[str, str] = {}
    try:
        position_env(env, game=game, actions=actions, t=t, seed=seed, level_id=level_id, prog=prog)

        for label, wm_ns in [("entropy_wm", wm_entropy), ("firstN_wm", wm_firstn)]:
            sub = os.path.join(game_dir, label)
            os.makedirs(sub, exist_ok=True)
            basename = f"t{t:05d}_K{k}_action_{primary}"
            wm_compact, _, _, werr, _ = build_wm_one_step_branch_table(
                init_fn=wm_ns["init_state"],
                step_fn=wm_ns["step"],
                wm_ns=wm_ns,
                actions=[primary],
                real_history=[],
                real_objects_snapshot=real_snap,
                noop_action="NOOP",
                fire_commit_chain_len=k,
                wm_lookahead_source="current_real_state",
                lives_from_compact=lives_fb,
                prog=prog,
                wm_preview_frame_dir=sub,
                wm_preview_basename=basename,
            )
            if werr:
                raise RuntimeError(f"{label} WM failed: {werr}")
            png = os.path.join(sub, f"{basename}_pred_{primary}.png")
            if not os.path.isfile(png):
                st = rpe._build_wm_state_from_real_snapshot(wm_ns["init_state"], real_snap, wm_ns)
                for ma in micro_actions_for_branch_preview(primary, "NOOP", k):
                    wm_ns["step"](st, ma)
                _safe_render_wm_png(wm_ns, st, png, prog)
            saved[label] = png
            ent = wm_compact.get(primary) or {}
            print(
                f"  {label}: action={primary} player_xy={ent.get('player_xy')} -> {png}",
                flush=True,
            )
    finally:
        try:
            env.close()
        except Exception:
            pass

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=["montezumarevenge"])
    parser.add_argument("--t", type=int, default=100)
    parser.add_argument(
        "--out-dir",
        default=os.path.join(repo_root(), "planning_exec_logs", "v5_kstep_wm_preview"),
    )
    args = parser.parse_args()

    sys.path.insert(0, repo_root())
    from mindstudio.agent.mindstudio_agent import _load_transitions_jsonl

    prog = logging.getLogger("preview")
    prog.setLevel(logging.INFO)

    manifest: Dict[str, Any] = {"t": args.t, "games": {}}
    for game in args.games:
        base = os.path.join(
            repo_root(), "experiments", "mindstudio", f"{game}_v5_predefined", "runs", V5_BASELINE_RUNS[game]
        )
        fn = os.path.join(
            repo_root(), "experiments", "mindstudio", f"{game}_v5_predefined", "runs", V5_FIRSTN_RUNS[game]
        )
        sp = session_path_from_trace(base)
        if not sp:
            print(f"[skip] {game}: no session", flush=True)
            continue
        meta = session_meta(sp)
        transitions = _load_transitions_jsonl(os.path.join(base, "data", "transitions.jsonl"))
        k = FIRE_COMMIT_K[game]
        print(f"\n=== {game} t={args.t} K={k} ===", flush=True)
        paths = save_previews(
            game,
            t=args.t,
            out_dir=args.out_dir,
            seed=int(meta["seed"]),
            level_id=str(meta["level_id"]),
            transitions=transitions,
            wm_entropy=load_wm_ns(base),
            wm_firstn=load_wm_ns(fn),
            prog=prog,
        )
        manifest["games"][game] = {"K": k, "paths": paths}

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n[ok] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
