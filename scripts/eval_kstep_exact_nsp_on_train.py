#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-train planning-style exact NSP on train (no LLM, no splits).

At each transition t:
  action = transitions[t].action
  REAL: build_real_one_step_branch_table (K-frame hold)
  WM:   build_wm_one_step_branch_table from current_real_state snapshot
  score: pred_xy == real_xy  (planner wm_next_state_prediction_precision_vs_real)

Usage:
  python3 scripts/eval_kstep_exact_nsp_on_train.py --save-rows --save-viz
  python3 scripts/eval_kstep_exact_nsp_on_train.py --games montezumarevenge --limit 300 --save-viz
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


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


def player_xy(ent: Any) -> Optional[Tuple[int, int]]:
    from mindstudio.subgoal_montezuma.lookahead_tables import normalize_player_xy_tuple

    if not isinstance(ent, dict) or ent.get("rollout_error"):
        return None
    return normalize_player_xy_tuple(ent.get("player_xy"))


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0, "exact": None, "tol5": None, "mean_manhattan": None}
    n = len(rows)
    return {
        "n": n,
        "exact": round(sum(1 for r in rows if r["exact"]) / n, 4),
        "tol5": round(sum(1 for r in rows if r["dist"] <= 5) / n, 4),
        "mean_manhattan": round(sum(r["dist"] for r in rows) / n, 3),
    }


def summarize_by_action(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(r["action"])].append(r)
    return {act: summarize(rs) for act, rs in sorted(buckets.items())}


def uses_replay_real(*, env: Any, seed: int) -> bool:
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        ale_snapshot_restore_reliable,
        montezuma_ale,
    )

    ale = montezuma_ale(env)
    return ale is None or not ale_snapshot_restore_reliable(ale)


def _bucket_add(buckets: Dict[str, Dict[str, int]], action: str, exact: bool) -> None:
    for key in ("__ALL__", action):
        row = buckets.setdefault(key, {"n": 0, "exact_hits": 0})
        row["n"] += 1
        if exact:
            row["exact_hits"] += 1


def _planner_report(rows: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
    from mindstudio.subgoal_montezuma.lookahead_tables import finalize_wm_next_state_precision_report

    buckets: Dict[str, Dict[str, int]] = {}
    for r in rows:
        _bucket_add(buckets, str(r["action"]), bool(r["exact"]))
    return finalize_wm_next_state_precision_report(buckets, skips={}, fire_commit_chain_len=k)


def eval_full_train(
    game: str,
    transitions: List[Any],
    *,
    k: int,
    seed: int,
    level_id: str,
    wm_nses: Dict[str, Dict[str, Any]],
    prog: logging.Logger,
    save_rows: bool = False,
    save_viz: bool = False,
    viz_dir: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    from mindstudio.agent.evaluation_singlestep import _get_real_objects
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        build_real_one_step_branch_table,
        build_wm_one_step_branch_table,
    )

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    actions = [str(t.action) for t in transitions]
    max_t = len(transitions) - k
    empty = {name: summarize([]) for name in wm_nses}
    if max_t < 0:
        return empty, []

    env = make(game, render_mode="none")
    rows_by_wm: Dict[str, List[Dict[str, Any]]] = {n: [] for n in wm_nses}
    merged_rows: List[Dict[str, Any]] = []
    replay_real = True
    replay_pos = 0

    try:
        env.reset(level_id=level_id, seed=seed)
        try:
            env.step("NOOP")
        except Exception:
            pass
        replay_real = uses_replay_real(env=env, seed=seed)
        if not replay_real:
            print("    REAL: ALE clone (incremental env, no per-t replay)", flush=True)
        else:
            print("    REAL: reset+replay prefix each t (v4 unreliable clone)", flush=True)

        for t in range(max_t + 1):
            if t > 0 and t % 100 == 0:
                print(f"    t={t}/{max_t}", flush=True)

            primary = actions[t]
            real_snap = {"objects": list(_get_real_objects(transitions[t]) or [])}
            lives_fb: Dict[str, Any] = {}
            for ob in real_snap.get("objects") or []:
                if isinstance(ob, dict) and ob.get("type") == "Player" and ob.get("lives") is not None:
                    lives_fb["lives"] = ob.get("lives")
                    break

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

            real_viz_dir = None
            real_basename = ""
            if save_viz and viz_dir:
                real_viz_dir = os.path.join(viz_dir, game, "real")
                os.makedirs(real_viz_dir, exist_ok=True)
                real_basename = f"t{t:05d}"

            try:
                real_compact, _, _, rerr, _ = build_real_one_step_branch_table(
                    env,
                    [primary],
                    prog,
                    real_preview_frame_dir=real_viz_dir,
                    real_preview_basename=real_basename,
                    **real_kw,
                )
            except Exception:
                continue
            if rerr:
                continue
            r_xy = player_xy(real_compact.get(primary))
            if r_xy is None:
                continue

            merged: Dict[str, Any] = {
                "t": t,
                "action": primary,
                "real_xy": list(r_xy),
                "wms": {},
            }
            if save_viz and real_viz_dir:
                real_png = os.path.join(real_viz_dir, f"{real_basename}_pred_{primary}.png")
                if os.path.isfile(real_png):
                    merged["real_png"] = real_png

            for wm_name, wm_ns in wm_nses.items():
                wm_viz_dir = None
                wm_basename = ""
                if save_viz and viz_dir:
                    wm_viz_dir = os.path.join(viz_dir, game, wm_name)
                    os.makedirs(wm_viz_dir, exist_ok=True)
                    wm_basename = f"t{t:05d}"

                try:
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
                        wm_preview_frame_dir=wm_viz_dir,
                        wm_preview_basename=wm_basename,
                    )
                except Exception:
                    continue
                if werr:
                    continue
                w_xy = player_xy(wm_compact.get(primary))
                if w_xy is None:
                    continue
                dist = abs(w_xy[0] - r_xy[0]) + abs(w_xy[1] - r_xy[1])
                exact = w_xy == r_xy
                row = {"t": t, "action": primary, "dist": dist, "exact": exact}
                rows_by_wm[wm_name].append(row)
                if save_rows or save_viz:
                    wm_entry: Dict[str, Any] = {
                        "pred_xy": list(w_xy),
                        "dist": dist,
                        "exact": exact,
                    }
                    if save_viz and wm_viz_dir:
                        wm_png = os.path.join(wm_viz_dir, f"{wm_basename}_pred_{primary}.png")
                        if os.path.isfile(wm_png):
                            wm_entry["png"] = wm_png
                    merged["wms"][wm_name] = wm_entry

            if (save_rows or save_viz) and merged["wms"]:
                merged_rows.append(merged)

    finally:
        try:
            env.close()
        except Exception:
            pass

    metrics: Dict[str, Dict[str, Any]] = {}
    for name, rows in rows_by_wm.items():
        metrics[name] = summarize(rows)
        metrics[name]["by_action"] = summarize_by_action(rows)
        metrics[name]["wm_next_state_prediction_precision_vs_real"] = _planner_report(rows, k)
    return metrics, merged_rows


def default_out_json(onestep: bool) -> str:
    name = "v5_onestep_exact_nsp_train.json" if onestep else "v5_kstep_exact_nsp_train.json"
    return os.path.join(repo_root(), "planning_exec_logs", name)


def default_rows_dir(onestep: bool) -> str:
    sub = "v5_onestep_nsp_rows" if onestep else "v5_kstep_nsp_rows"
    return os.path.join(repo_root(), "planning_exec_logs", sub)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=list(V5_BASELINE_RUNS.keys()))
    parser.add_argument("--onestep", action="store_true", help="K=1 one-step lookahead")
    parser.add_argument("--limit", type=int, default=None, help="use first N train transitions only")
    parser.add_argument("--save-rows", action="store_true", help="write per-t jsonl rows")
    parser.add_argument("--save-viz", action="store_true", help="save REAL+WM K-step preview PNGs")
    parser.add_argument("--viz-dir", default=None)
    parser.add_argument("--write-table", action="store_true", help="render markdown table after eval")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--rows-dir", default=None)
    args = parser.parse_args()

    out_json = args.out_json or default_out_json(args.onestep)
    rows_dir = args.rows_dir or default_rows_dir(args.onestep)
    viz_dir = args.viz_dir or os.path.join(repo_root(), "planning_exec_logs", "v5_kstep_nsp_viz")
    if args.save_rows:
        os.makedirs(rows_dir, exist_ok=True)
    if args.save_viz:
        os.makedirs(viz_dir, exist_ok=True)

    sys.path.insert(0, repo_root())
    from mindstudio.agent.mindstudio_agent import _load_transitions_jsonl

    prog = logging.getLogger("kstep")
    prog.setLevel(logging.ERROR)

    results: List[Dict[str, Any]] = []
    for game in args.games:
        base = os.path.join(
            repo_root(), "experiments", "mindstudio", f"{game}_v5_predefined", "runs", V5_BASELINE_RUNS[game]
        )
        fn = os.path.join(
            repo_root(), "experiments", "mindstudio", f"{game}_v5_predefined", "runs", V5_FIRSTN_RUNS[game]
        )
        sp = session_path_from_trace(base)
        if not sp:
            continue
        meta = session_meta(sp)
        transitions = _load_transitions_jsonl(os.path.join(base, "data", "transitions.jsonl"))
        train_total = len(transitions)
        if args.limit is not None:
            transitions = transitions[: args.limit]
        k = 1 if args.onestep else FIRE_COMMIT_K[game]
        wm_nses = {"entropy_wm": load_wm_ns(base), "firstN_wm": load_wm_ns(fn)}

        mode = "onestep" if args.onestep else "kstep"
        lim_note = f" (first {len(transitions)}/{train_total})" if args.limit else ""
        print(f"\n=== {game} {mode} K={k} T={len(transitions)}{lim_note} ===", flush=True)
        metrics, merged_rows = eval_full_train(
            game,
            transitions,
            k=k,
            seed=int(meta["seed"]),
            level_id=str(meta["level_id"]),
            wm_nses=wm_nses,
            prog=prog,
            save_rows=args.save_rows,
            save_viz=args.save_viz,
            viz_dir=viz_dir if args.save_viz else None,
        )
        row = {
            "game": game,
            "mode": mode,
            "K": k,
            "train_steps": len(transitions),
            "train_total": train_total,
            "limit": args.limit,
            "viz_dir": viz_dir if args.save_viz else None,
            "wms": metrics,
        }
        results.append(row)

        if args.save_rows and merged_rows:
            rows_path = os.path.join(rows_dir, f"{game}.jsonl")
            with open(rows_path, "w", encoding="utf-8") as f:
                for mr in merged_rows:
                    f.write(json.dumps(mr, ensure_ascii=False) + "\n")
            print(f"  [rows] {rows_path} ({len(merged_rows)} lines)", flush=True)

        for wm_name, m in metrics.items():
            print(
                f"  {wm_name}: n={m['n']} exact={m['exact']} tol5={m['tol5']} mean={m['mean_manhattan']}",
                flush=True,
            )

        # incremental summary so a crash mid-run still leaves partial results
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[ok] {out_json}")

    if args.write_table:
        import subprocess

        out_md = out_json.replace(".json", ".md")
        subprocess.check_call(
            [
                sys.executable,
                os.path.join(repo_root(), "scripts", "render_kstep_nsp_table.py"),
                "--json",
                out_json,
                "--out-md",
                out_md,
            ]
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
