#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Planning-style NSP on train splits (same metric as wm_next_state_prediction_precision_vs_real).

For each eval timestep t in {entropy N, first N, full train}:
  - primary = transition[t].action
  - REAL: replay prefix actions[0:t] + hold primary K frames → player_xy
  - WM:   inject REAL snapshot at t + hold primary K frames → player_xy
  - hit if pred_xy == real_xy (exact pixel, 0 tolerance)

Optimizations vs v1:
  - Snapshots at all t computed in one O(T) env forward pass per split.
  - REAL K-hold computed once per t and shared across both WMs.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V5_BASELINE_RUNS: Dict[str, str] = {
    "skiing": "20260523_122358_3a107c6a",
    "assault": "20260523_160504_bf7798b9",
    "alien": "20260523_161552_5d80c8a3",
    "montezumarevenge": "20260523_162556_c70306c3",
}

V5_FIRSTN_RUNS: Dict[str, str] = {
    "skiing": "20260524_023232_a6ba416f",
    "assault": "20260524_023632_9312eaa9",
    "alien": "20260524_024310_332e3440",
    "montezumarevenge": "20260524_025342_0fa74539",
}

FIRE_COMMIT_K: Dict[str, int] = {
    "skiing": 16,
    "assault": 8,
    "alien": 8,
    "montezumarevenge": 8,
}


def repo_root() -> str:
    return REPO


def session_path_from_trace(run_dir: str) -> Optional[str]:
    trace = os.path.join(run_dir, "trace.jsonl")
    if not os.path.isfile(trace):
        return None
    with open(trace, encoding="utf-8") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("kind") != "run_start":
                continue
            sp = ((ev.get("payload") or {}).get("config") or {}).get("session_path")
            if sp and os.path.isfile(sp):
                return sp
    return None


def load_session_meta(session_path: str) -> Dict[str, Any]:
    with open(session_path, encoding="utf-8") as f:
        sess = json.load(f)
    return {"seed": sess.get("seed", 0), "level_id": sess.get("level_id", "default")}


def load_wm_code(run_dir: str) -> str:
    with open(os.path.join(run_dir, "artifacts", "wm", "selected.py"), encoding="utf-8") as f:
        return f.read()


def exec_wm(code: str) -> Dict[str, Any]:
    from mindstudio.agent.evaluation import _safe_exec_wm

    ns = _safe_exec_wm(code)
    if ns is None:
        raise RuntimeError("WM code failed to execute")
    if not callable(ns.get("init_state")) or not callable(ns.get("step")):
        raise RuntimeError("WM missing init_state/step")
    return ns


def manhattan(wx: int, wy: int, rx: int, ry: int) -> int:
    return abs(wx - rx) + abs(wy - ry)


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0, "exact": None, "tol3": None, "tol5": None, "mean_manhattan": None}
    n = len(rows)
    return {
        "n": n,
        "exact": round(sum(1 for r in rows if r["exact"]) / n, 4),
        "tol3": round(sum(1 for r in rows if r["dist"] <= 3) / n, 4),
        "tol5": round(sum(1 for r in rows if r["dist"] <= 5) / n, 4),
        "mean_manhattan": round(sum(r["dist"] for r in rows) / n, 3),
    }


def make_game_env(game: str) -> Any:
    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    return make(game, render_mode="rgb_array")


def reset_env(env: Any, *, seed: int, level_id: str, prog: logging.Logger) -> None:
    from mindstudio.subgoal_montezuma.lookahead_tables import replay_real_env_checkpoint

    replay_real_env_checkpoint(
        env,
        seed=seed,
        level_id=level_id,
        noop_action="NOOP",
        prefix_actions=[],
        prime_noop=True,
        prog=prog,
    )


def precompute_snapshots(
    env: Any,
    actions: List[str],
    valid_ts: List[int],
    *,
    seed: int,
    level_id: str,
    prog: logging.Logger,
) -> Dict[int, Dict[str, Any]]:
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

    if not valid_ts:
        return {}
    need = set(valid_ts)
    max_t = max(valid_ts)
    reset_env(env, seed=seed, level_id=level_id, prog=prog)
    snaps: Dict[int, Dict[str, Any]] = {}
    for t in range(max_t + 1):
        if t in need:
            snaps[t] = rpe._real_env_all_objects_snapshot(env)
        if t <= max_t and t < len(actions):
            env.step(actions[t])
    return snaps


def eval_real_k_hold(
    env: Any,
    *,
    seed: int,
    level_id: str,
    prefix: List[str],
    primary: str,
    k: int,
    prog: logging.Logger,
) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        micro_actions_for_branch_preview,
        normalize_player_xy_tuple,
        replay_real_env_checkpoint,
        _run_env_micro_rollout,
    )

    try:
        replay_real_env_checkpoint(
            env,
            seed=seed,
            level_id=level_id,
            noop_action="NOOP",
            prefix_actions=prefix,
            prime_noop=True,
            prog=prog,
        )
        micro = micro_actions_for_branch_preview(primary, "NOOP", k)
        _run_env_micro_rollout(env, micro)
        compact = rpe._compact_real_env_state(env)
        xy = normalize_player_xy_tuple(compact.get("player_xy"))
        return xy, None
    except Exception as ex:
        return None, str(ex)


def eval_wm_k_hold(
    wm_ns: Dict[str, Any],
    real_snap: Dict[str, Any],
    primary: str,
    k: int,
) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        micro_actions_for_branch_preview,
        normalize_player_xy_tuple,
        wm_brief_to_compact_branch_entry,
    )

    try:
        st = rpe._build_wm_state_from_real_snapshot(wm_ns["init_state"], real_snap, wm_ns)
        for ma in micro_actions_for_branch_preview(primary, "NOOP", k):
            wm_ns["step"](st, ma)
        ent = wm_brief_to_compact_branch_entry(rpe._wm_brief_snapshot(wm_ns, st), lives_fallback=None)
        if ent.get("rollout_error"):
            return None, str(ent.get("rollout_error"))
        return normalize_player_xy_tuple(ent.get("player_xy")), None
    except Exception as ex:
        return None, str(ex)


def eval_split(
    game: str,
    *,
    actions: List[str],
    eval_indices: Set[int],
    k: int,
    seed: int,
    level_id: str,
    wm_nses: Dict[str, Dict[str, Any]],
    prog: logging.Logger,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    valid_ts = sorted(
        t for t in eval_indices if 0 <= t < len(actions) and t + k <= len(actions)
    )
    skips = {
        "out_of_range_or_horizon": len(eval_indices) - len(valid_ts),
    }

    env = make_game_env(game)
    try:
        snaps = precompute_snapshots(
            env, actions, valid_ts, seed=seed, level_id=level_id, prog=prog
        )

        real_by_t: Dict[int, Tuple[int, int]] = {}
        real_errs = 0
        for i, t in enumerate(valid_ts):
            if i % 50 == 0 and i > 0:
                print(f"      REAL {i}/{len(valid_ts)}", flush=True)
            real_xy, err = eval_real_k_hold(
                env,
                seed=seed,
                level_id=level_id,
                prefix=actions[:t],
                primary=actions[t],
                k=k,
                prog=prog,
            )
            if err or real_xy is None:
                real_errs += 1
                continue
            real_by_t[t] = real_xy
        if real_errs:
            skips["real_error"] = real_errs

        metrics_by_wm: Dict[str, Dict[str, Any]] = {}
        for wm_name, wm_ns in wm_nses.items():
            rows: List[Dict[str, Any]] = []
            wm_errs = 0
            for t in valid_ts:
                if t not in real_by_t or t not in snaps:
                    continue
                wm_xy, err = eval_wm_k_hold(wm_ns, snaps[t], actions[t], k)
                if err or wm_xy is None:
                    wm_errs += 1
                    continue
                rx, ry = real_by_t[t]
                dist = manhattan(wm_xy[0], wm_xy[1], rx, ry)
                rows.append(
                    {
                        "t": t,
                        "action": actions[t],
                        "dist": dist,
                        "exact": wm_xy == (rx, ry),
                    }
                )
            if wm_errs:
                skips[f"{wm_name}_wm_error"] = wm_errs
            metrics_by_wm[wm_name] = summarize(rows)
    finally:
        try:
            env.close()
        except Exception:
            pass

    return skips, metrics_by_wm


def write_report(all_rows: List[Dict[str, Any]], report_path: str) -> None:
    lines = [
        "# Planning-style NSP on train splits",
        "",
        "Same metric as planning `wm_next_state_prediction_precision_vs_real`:",
        "from REAL snapshot at step t, hold `transition[t].action` for K frames, compare WM vs ALE player `(x,y)`.",
        "**Exact hit** = 0px tolerance (`pred_xy == real_xy`). Also report ≤3px, ≤5px, mean Manhattan Δ.",
        "",
        "K: skiing=16, assault/alien/montezuma=8.",
        "",
        "## Exact-pixel NSP (`exact`)",
        "",
        "| Game | WM | 商选N | 前N | 全train |",
        "|------|-----|------|-----|---------|",
    ]
    for row in all_rows:
        g = row["game"]
        for wm_name, label in [("entropy_wm", "商选WM"), ("firstN_wm", "顺序WM")]:
            w = row["wms"][wm_name]

            def cell(k: str) -> str:
                v = w.get(k, {}).get("exact")
                return "—" if v is None else f"{v:.4f}"

            lines.append(f"| {g} | {label} | {cell('entropy_N')} | {cell('firstN')} | {cell('full_train')} |")

    lines.extend(["", "## ≤5px hit rate", "", "| Game | WM | 商选N | 前N | 全train |", "|------|-----|------|-----|---------|"])
    for row in all_rows:
        g = row["game"]
        for wm_name, label in [("entropy_wm", "商选WM"), ("firstN_wm", "顺序WM")]:
            w = row["wms"][wm_name]

            def cell5(k: str) -> str:
                v = w.get(k, {}).get("tol5")
                return "—" if v is None else f"{v:.4f}"

            lines.append(f"| {g} | {label} | {cell5('entropy_N')} | {cell5('firstN')} | {cell5('full_train')} |")

    lines.extend(["", "## Mean Manhattan Δ (px)", "", "| Game | WM | 商选N | 前N | 全train |", "|------|-----|------|-----|---------|"])
    for row in all_rows:
        g = row["game"]
        for wm_name, label in [("entropy_wm", "商选WM"), ("firstN_wm", "顺序WM")]:
            w = row["wms"][wm_name]

            def cellm(k: str) -> str:
                v = w.get(k, {}).get("mean_manhattan")
                return "—" if v is None else f"{v:.3f}"

            lines.append(f"| {g} | {label} | {cellm('entropy_N')} | {cellm('firstN')} | {cellm('full_train')} |")

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Planning-style NSP on train splits")
    parser.add_argument("--games", nargs="+", default=list(V5_BASELINE_RUNS.keys()))
    parser.add_argument(
        "--report",
        default=os.path.join(repo_root(), "planning_exec_logs", "v5_planning_nsp_on_splits.md"),
    )
    parser.add_argument(
        "--json",
        default=os.path.join(repo_root(), "planning_exec_logs", "v5_planning_nsp_on_splits.json"),
    )
    args = parser.parse_args()

    sys.path.insert(0, repo_root())
    from mindstudio.agent.mindstudio_agent import _load_transitions_jsonl

    prog = logging.getLogger("eval_planning_nsp")
    prog.setLevel(logging.WARNING)

    # Keep prior results when running a subset of games.
    existing: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(args.json):
        try:
            for row in json.load(open(args.json, encoding="utf-8")):
                existing[row["game"]] = row
        except Exception:
            pass

    for game in args.games:
        base_dir = os.path.join(
            repo_root(), "experiments", "mindstudio", f"{game}_v5_predefined", "runs", V5_BASELINE_RUNS[game]
        )
        fn_dir = os.path.join(
            repo_root(), "experiments", "mindstudio", f"{game}_v5_predefined", "runs", V5_FIRSTN_RUNS[game]
        )
        session_path = session_path_from_trace(base_dir)
        if not session_path:
            print(f"[skip] {game}: no session_path", file=sys.stderr)
            continue

        meta = load_session_meta(session_path)
        transitions = _load_transitions_jsonl(os.path.join(base_dir, "data", "transitions.jsonl"))
        ent_doc = json.load(open(os.path.join(base_dir, "data", "entropy_selected.json")))
        n_sel = int(ent_doc["selected_count"])
        splits = {
            "entropy_N": set(ent_doc["timesteps_chronological"]),
            "firstN": set(range(n_sel)),
            "full_train": set(range(len(transitions))),
        }
        k = FIRE_COMMIT_K.get(game, 8)
        actions = [str(t.action) for t in transitions]
        wm_nses = {
            "entropy_wm": exec_wm(load_wm_code(base_dir)),
            "firstN_wm": exec_wm(load_wm_code(fn_dir)),
        }

        print(f"\n=== {game} K={k} N={n_sel} total={len(transitions)} ===", flush=True)
        game_row: Dict[str, Any] = {
            "game": game,
            "K": k,
            "N": n_sel,
            "total": len(transitions),
            "wms": {"entropy_wm": {}, "firstN_wm": {}},
        }

        for split_name, indices in splits.items():
            print(f"  split {split_name} ({len(indices)} indices)...", flush=True)
            skips, metrics_by_wm = eval_split(
                game,
                actions=actions,
                eval_indices=indices,
                k=k,
                seed=int(meta["seed"]),
                level_id=str(meta["level_id"]),
                wm_nses=wm_nses,
                prog=prog,
            )
            for wm_name, metrics in metrics_by_wm.items():
                game_row["wms"][wm_name][split_name] = metrics
                game_row["wms"][wm_name][f"{split_name}_skips"] = skips
                print(
                    f"    {wm_name}: n={metrics.get('n')} exact={metrics.get('exact')} "
                    f"tol5={metrics.get('tol5')} mean={metrics.get('mean_manhattan')}",
                    flush=True,
                )

        existing[game] = game_row

    all_rows = [existing[g] for g in V5_BASELINE_RUNS if g in existing]
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)
    write_report(all_rows, args.report)
    print(f"\n[ok] JSON: {args.json}")
    print(f"[ok] report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
