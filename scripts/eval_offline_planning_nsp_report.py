#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline planning-style NSP report (no LLM-as-Planner).

Replays actions from run ``data/transitions.jsonl`` and, at each timestep t,
compares WM vs ALE K-frame hold previews — same metrics as online planning:

  - Chosen-action NSP (exact): ``wm_next_state_prediction_precision_vs_real``
  - Branch NSP (exact): ``wm_vs_real_parallel_branch_prediction``

K matches online ``fire_commit_chain_len`` (skiing=16, assault/alien/montezuma=8).
Branch candidates = ``[patch_actions]`` from ``games/<game>/prompt_settings_en.txt``.

Usage:
  python3 scripts/eval_offline_planning_nsp_report.py \\
    experiments/mindstudio/alien_v6_predefined/runs --game alien

  python3 scripts/eval_offline_planning_nsp_report.py \\
    experiments/mindstudio/alien_v6_predefined/runs/20260526_001720_2d3cb1fa --game alien \\
    --limit 100
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

WmBranchBuilder = Callable[
    [List[str], Dict[str, Any], Dict[str, Any], int, logging.Logger],
    Tuple[Dict[str, Any], str],
]

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FIRE_COMMIT_K: Dict[str, int] = {
    "skiing": 16,
    "assault": 8,
    "alien": 8,
    "montezumarevenge": 8,
}

DATA_SOURCE_CHOICES = ("predefined", "random1000")


def repo_root() -> str:
    return REPO


def load_session_transitions(
    game: str,
    data_source: str = "predefined",
    level_id: str = "default",
) -> Tuple[List[Any], str]:
    from scripts.real_lookahead_cache import load_transitions_for_session, resolve_session_path

    session_path = resolve_session_path(game, data_source, level_id)
    return load_transitions_for_session(session_path), session_path


def session_seed_level(session_path: str) -> Tuple[int, str]:
    with open(session_path, encoding="utf-8") as f:
        sess = json.load(f)
    return int(sess.get("seed", 0)), str(sess.get("level_id") or "default")


def load_real_cache_for_data_source(
    game: str,
    k: int,
    limit: Optional[int],
    data_source: str,
) -> Optional[Dict[str, Any]]:
    from scripts.real_lookahead_cache import cache_path, default_cache_limit, load_cache

    lim = int(limit if limit is not None else default_cache_limit(game))
    cp = cache_path(game, data_source, k=k, limit=lim)
    if not os.path.isfile(cp):
        cp_fallback = cache_path(game, data_source, k=k, limit=default_cache_limit(game))
        cp = cp_fallback if os.path.isfile(cp_fallback) else cp
    if not os.path.isfile(cp):
        print(f"[warn] REAL cache missing for {data_source}: {cp}", flush=True, file=sys.stderr)
        return None
    cache = load_cache(cp)
    cache["_loaded_path"] = cp
    print(f"[info] using REAL cache ({data_source}): {cp}", flush=True, file=sys.stderr)
    return cache


def _experiment_root_from_runs_path(runs_path: str) -> str:
    p = os.path.abspath(runs_path)
    if os.path.basename(p) == "runs":
        return os.path.dirname(p)
    parent = os.path.dirname(p)
    if os.path.basename(parent) == "runs":
        return os.path.dirname(parent)
    return parent


def _list_run_dirs(runs_root: str) -> List[str]:
    if not os.path.isdir(runs_root):
        return []
    wm = os.path.join(runs_root, "artifacts", "wm")
    if os.path.isdir(wm):
        return [os.path.abspath(runs_root)]
    out: List[str] = []
    for name in sorted(os.listdir(runs_root)):
        p = os.path.join(runs_root, name)
        if os.path.isdir(p) and os.path.isdir(os.path.join(p, "artifacts", "wm")):
            out.append(os.path.abspath(p))
    return out


def _parse_trace_llm(trace_path: str) -> Optional[str]:
    if not os.path.isfile(trace_path):
        return None
    try:
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("kind") == "run_start":
                    cfg = (rec.get("payload") or {}).get("config") or {}
                    m = cfg.get("deepinfra_model")
                    if m:
                        return str(m)
    except (json.JSONDecodeError, OSError):
        return None
    return None


def _parse_trace_meta(trace_path: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"seed": 0, "level_id": "default", "session_path": None}
    if not os.path.isfile(trace_path):
        return out
    try:
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("kind") != "run_start":
                    continue
                cfg = (rec.get("payload") or {}).get("config") or {}
                out["level_id"] = str(cfg.get("level") or "default")
                out["session_path"] = cfg.get("session_path")
                sp = out["session_path"]
                if sp and os.path.isfile(sp):
                    with open(sp, encoding="utf-8") as sf:
                        sess = json.load(sf)
                    out["seed"] = int(sess.get("seed", 0))
                break
    except (json.JSONDecodeError, OSError, ValueError, TypeError):
        pass
    return out


def load_wm_ns(run_dir: str, wm_file: str = "selected.py") -> Dict[str, Any]:
    from mindstudio.agent.evaluation import _safe_exec_wm

    path = os.path.join(run_dir, "artifacts", "wm", wm_file)
    with open(path, encoding="utf-8") as f:
        ns = _safe_exec_wm(f.read())
    if ns is None or not callable(ns.get("init_state")) or not callable(ns.get("step")):
        raise RuntimeError(f"bad WM: {path}")
    return ns


def load_branch_actions(game: str, env: Any) -> List[str]:
    from mindstudio.agent.evaluation_singlestep import _load_patch_actions

    env_actions = set(env.action_space())
    patch = _load_patch_actions(game, repo_root=repo_root())
    if patch:
        filtered = [a for a in patch if a in env_actions]
        if filtered:
            return list(filtered)
    return sorted(str(a) for a in env_actions)


def player_xy(ent: Any) -> Optional[Tuple[int, int]]:
    from mindstudio.subgoal_montezuma.lookahead_tables import normalize_player_xy_tuple

    if not isinstance(ent, dict) or ent.get("rollout_error"):
        return None
    return normalize_player_xy_tuple(ent.get("player_xy"))


def _bucket_add(buckets: Dict[str, Dict[str, int]], action: str, exact: bool) -> None:
    for key in ("__ALL__", action):
        row = buckets.setdefault(key, {"n": 0, "exact_hits": 0})
        row["n"] += 1
        if exact:
            row["exact_hits"] += 1


def uses_replay_real(*, env: Any, seed: int) -> bool:
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        ale_snapshot_restore_reliable,
        montezuma_ale,
    )

    ale = montezuma_ale(env)
    return ale is None or not ale_snapshot_restore_reliable(ale)


def eval_offline_planning_nsp(
    game: str,
    transitions: List[Any],
    *,
    branch_actions: List[str],
    k: int,
    seed: int,
    level_id: str,
    prog: logging.Logger,
    limit: Optional[int] = None,
    real_cache: Optional[Dict[str, Any]] = None,
    wm_ns: Optional[Dict[str, Any]] = None,
    wm_branch_builder: Optional[WmBranchBuilder] = None,
) -> Dict[str, Any]:
    from mindstudio.agent.evaluation_singlestep import _get_real_objects
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        build_real_one_step_branch_table,
        build_wm_one_step_branch_table,
        finalize_wm_next_state_precision_report,
        finalize_wm_real_branch_compare_report,
    )

    if wm_ns is None and wm_branch_builder is None:
        raise ValueError("eval_offline_planning_nsp requires wm_ns or wm_branch_builder")

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    actions = [str(t.action) for t in transitions]
    if limit is not None:
        actions = actions[:limit]
        transitions = transitions[:limit]

    max_t = len(transitions) - k
    cache_by_t: Dict[int, Dict[str, Any]] = {}
    replay_mode = "reset+replay"
    if real_cache:
        from scripts.real_lookahead_cache import cache_steps_by_t

        cache_by_t = cache_steps_by_t(real_cache)
        replay_mode = str(real_cache.get("replay_mode") or replay_mode)
        cache_max_t = max(cache_by_t.keys()) if cache_by_t else -1
        max_t = min(max_t, cache_max_t)

    skips: Dict[str, int] = {}
    chosen_buckets: Dict[str, Dict[str, int]] = {}
    branch_buckets: Dict[str, Dict[str, int]] = {}
    rounds_all_exact = 0
    rounds_full_pairs = 0

    if max_t < 0:
        return {
            "K": k,
            "train_steps": len(transitions),
            "branch_actions": branch_actions,
            "skips": {"horizon": len(transitions)},
            "wm_next_state_prediction_precision_vs_real": finalize_wm_next_state_precision_report(
                {}, skips=skips, fire_commit_chain_len=k
            ),
            "wm_vs_real_parallel_branch_prediction": finalize_wm_real_branch_compare_report(
                {},
                skips=skips,
                fire_commit_chain_len=k,
                rounds_all_eight_exact=0,
                rounds_full_eight_pairs=0,
            ),
        }

    env = None
    replay_real = True
    replay_pos = 0

    try:
        if not cache_by_t:
            env = make(game, render_mode="none")
            env.reset(level_id=level_id, seed=seed)
            try:
                env.step("NOOP")
            except Exception:
                pass
            replay_real = uses_replay_real(env=env, seed=seed)
            replay_mode = "reset+replay" if replay_real else "incremental_clone"

        for t in range(max_t + 1):
            if t > 0 and t % 100 == 0:
                print(f"    t={t}/{max_t}", flush=True, file=sys.stderr)

            primary = actions[t]
            # Assault predefined replay is mostly NOOP padding; skip those rounds entirely.
            if game == "assault" and primary == "NOOP":
                skips["assault_noop_primary"] = skips.get("assault_noop_primary", 0) + 1
                continue

            cached = cache_by_t.get(t)
            if cached:
                real_snap = {"objects": list(cached.get("real_objects") or [])}
                lives_fb: Dict[str, Any] = {}
                if cached.get("lives") is not None:
                    lives_fb["lives"] = cached.get("lives")
                table_actions = list(cached.get("table_actions") or branch_actions)
                if primary not in table_actions:
                    table_actions.append(primary)
                rerr = cached.get("real_error") or ""
                real_compact = dict(cached.get("real_compact") or {})
            else:
                real_snap = {"objects": list(_get_real_objects(transitions[t]) or [])}
                lives_fb = {}
                for ob in real_snap.get("objects") or []:
                    if isinstance(ob, dict) and ob.get("type") == "Player" and ob.get("lives") is not None:
                        lives_fb["lives"] = ob.get("lives")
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

                try:
                    real_compact, _, _, rerr, _ = build_real_one_step_branch_table(
                        env,
                        table_actions,
                        prog,
                        **real_kw,
                    )
                except Exception:
                    skips["real_exception"] = skips.get("real_exception", 0) + 1
                    continue

            if rerr:
                skips["real_branch_error"] = skips.get("real_branch_error", 0) + 1
                continue

            try:
                if wm_branch_builder is not None:
                    wm_compact, werr = wm_branch_builder(
                        table_actions, real_snap, lives_fb, k, prog
                    )
                else:
                    wm_compact, _, _, werr, _ = build_wm_one_step_branch_table(
                        init_fn=wm_ns["init_state"],
                        step_fn=wm_ns["step"],
                        wm_ns=wm_ns,
                        actions=table_actions,
                        real_history=[],
                        real_objects_snapshot=real_snap,
                        noop_action="NOOP",
                        fire_commit_chain_len=k,
                        wm_lookahead_source="current_real_state",
                        lives_from_compact=lives_fb,
                        prog=prog,
                    )
            except Exception:
                skips["wm_exception"] = skips.get("wm_exception", 0) + 1
                continue
            if werr:
                skips["wm_branch_error"] = skips.get("wm_branch_error", 0) + 1
                continue

            # Chosen-action NSP: session action at t
            r_chosen = player_xy(real_compact.get(primary))
            w_chosen = player_xy(wm_compact.get(primary))
            if r_chosen is None or w_chosen is None:
                skips["chosen_incomparable"] = skips.get("chosen_incomparable", 0) + 1
            else:
                _bucket_add(chosen_buckets, primary, w_chosen == r_chosen)

            # Branch NSP: all patch_actions
            comparable: Dict[str, bool] = {}
            for act in branch_actions:
                wm_ent = wm_compact.get(act)
                r_ent = real_compact.get(act)
                skip_wm = isinstance(wm_ent, dict) and wm_ent.get("rollout_error")
                skip_r = isinstance(r_ent, dict) and r_ent.get("rollout_error")
                w_xy = None if skip_wm else player_xy(wm_ent)
                r_xy = None if skip_r else player_xy(r_ent)
                if w_xy is None or r_xy is None:
                    continue
                hit = w_xy == r_xy
                comparable[act] = hit
                _bucket_add(branch_buckets, act, hit)

            nf = len(branch_actions)
            if len(comparable) == nf:
                rounds_full_pairs += 1
                if all(comparable.values()):
                    rounds_all_exact += 1

    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    return {
        "K": k,
        "train_steps": len(transitions),
        "eval_timesteps": max_t + 1 if max_t >= 0 else 0,
        "branch_actions": branch_actions,
        "replay_mode": replay_mode,
        "real_cache_path": (real_cache or {}).get("_loaded_path"),
        "skips": skips,
        "wm_next_state_prediction_precision_vs_real": finalize_wm_next_state_precision_report(
            chosen_buckets, skips=skips, fire_commit_chain_len=k
        ),
        "wm_vs_real_parallel_branch_prediction": finalize_wm_real_branch_compare_report(
            branch_buckets,
            skips=skips,
            fire_commit_chain_len=k,
            rounds_all_eight_exact=rounds_all_exact,
            rounds_full_eight_pairs=rounds_full_pairs,
        ),
    }


def _default_report_paths(experiment_root: str) -> Tuple[str, str]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(experiment_root, "offline_planning_nsp_reports")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"offline_nsp_{stamp}")
    return base + ".json", base + ".md"


def _fmt_rate(overall: Dict[str, Any] | None, *, pair_key: str) -> str:
    if not overall:
        return "—"
    n = overall.get("n_rounds_compared") or overall.get("n_pairwise_compared") or 0
    if not n:
        return "—"
    hits = overall.get("exact_hits", 0)
    rate = overall.get("exact_hit_rate")
    if rate is None:
        rate = hits / n
    return f"{rate:.4f} ({hits}/{n})"


def write_markdown(
    rows: List[Dict[str, Any]],
    path: str,
    *,
    title: str = "Offline planning NSP (no LLM-as-Planner)",
    subtitle: str = "Replays train session actions; K-frame hold previews match online planning metrics.",
) -> None:
    lines = [
        f"# {title}",
        "",
        subtitle,
        "",
        "## Summary",
        "",
        "| Game | Model | K | Chosen-action NSP (exact) | Branch NSP (exact) |",
        "|------|-------|---|---------------------------|---------------------|",
    ]
    for row in rows:
        if row.get("error"):
            lines.append(
                f"| {row.get('game', '?')} | {row.get('llm', '?')} | — | ERROR | {row.get('error')} |"
            )
            continue
        chosen = (row.get("wm_next_state_prediction_precision_vs_real") or {}).get(
            "overall_all_chosen_actions"
        )
        branch = (row.get("wm_vs_real_parallel_branch_prediction") or {}).get(
            "overall_pairwise_across_actions"
        )
        lines.append(
            f"| {row['game']} | {row.get('llm') or '?'} | {row.get('K')} | "
            f"{_fmt_rate(chosen, pair_key='n_rounds_compared')} | "
            f"{_fmt_rate(branch, pair_key='n_pairwise_compared')} |"
        )

    lines.extend(["", "## Per-action branch NSP (exact)", ""])
    all_actions: set[str] = set()
    for row in rows:
        br = row.get("wm_vs_real_parallel_branch_prediction") or {}
        all_actions.update((br.get("by_action") or {}).keys())
    if all_actions:
        action_order = sorted(all_actions)
        header = "| Game | Model | " + " | ".join(f"`{a}`" for a in action_order) + " |"
        sep = "|------|-------|" + "|".join(["---"] * len(action_order)) + "|"
        lines.extend([header, sep])
        for row in rows:
            if row.get("error"):
                continue
            br = row.get("wm_vs_real_parallel_branch_prediction") or {}
            by_act = br.get("by_action") or {}
            cells = []
            for act in action_order:
                ent = by_act.get(act)
                if not ent or not ent.get("n_pairwise_compared"):
                    cells.append("—")
                else:
                    n = ent["n_pairwise_compared"]
                    h = ent.get("exact_hits", 0)
                    r = ent.get("exact_hit_rate", h / n if n else 0)
                    cells.append(f"{r:.3f}")
            lines.append(f"| {row['game']} | {row.get('llm') or '?'} | " + " | ".join(cells) + " |")

    lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline planning NSP report (chosen + branch, exact pixel)")
    parser.add_argument("runs_path", help=".../runs or .../runs/<run_id>")
    parser.add_argument("--game", required=True, help="alien / assault / skiing / montezumarevenge")
    parser.add_argument("--wm-file", default="selected.py", help="WM file under artifacts/wm (default selected.py)")
    parser.add_argument("--limit", type=int, default=None, help="evaluate first N transitions only")
    parser.add_argument(
        "--real-cache",
        default="",
        help="path to precomputed REAL lookahead JSON (skip ALE replay)",
    )
    parser.add_argument(
        "--data-source",
        default="predefined",
        choices=DATA_SOURCE_CHOICES,
        help="replay session + REAL cache: predefined_sessions or random1000_sessions",
    )
    parser.add_argument(
        "--use-real-cache",
        action="store_true",
        help="auto-load REAL lookahead cache for --data-source",
    )
    parser.add_argument(
        "--use-predefined-cache",
        action="store_true",
        help="deprecated alias for --use-real-cache --data-source predefined",
    )
    parser.add_argument("--out-json", default="", help="output JSON path")
    parser.add_argument("--out-md", default="", help="output markdown path")
    parser.add_argument("--stdout-only", action="store_true", help="do not write report files")
    args = parser.parse_args()

    game = args.game.strip().lower()
    if game not in FIRE_COMMIT_K:
        print(f"[error] unsupported game: {game}", file=sys.stderr)
        return 2

    sys.path.insert(0, repo_root())
    from mindstudio.agent.mindstudio_agent import _load_transitions_jsonl

    runs_path = os.path.abspath(args.runs_path)
    run_dirs = _list_run_dirs(runs_path)
    if not run_dirs:
        print(f"[error] no runs with artifacts/wm under {runs_path}", file=sys.stderr)
        return 2

    experiment_root = _experiment_root_from_runs_path(runs_path)
    out_json = args.out_json.strip()
    out_md = args.out_md.strip()
    if not args.stdout_only and not out_json:
        out_json, out_md = _default_report_paths(experiment_root)

    prog = logging.getLogger("offline_nsp")
    prog.setLevel(logging.ERROR)

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    data_source = str(args.data_source).strip().lower()
    if args.use_predefined_cache and data_source == "predefined":
        use_cached_real = True
    else:
        use_cached_real = bool(args.use_real_cache or args.use_predefined_cache)

    k = FIRE_COMMIT_K[game]
    real_cache: Optional[Dict[str, Any]] = None
    if args.real_cache.strip():
        from scripts.real_lookahead_cache import load_cache

        cp = os.path.abspath(args.real_cache.strip())
        real_cache = load_cache(cp)
        real_cache["_loaded_path"] = cp
        print(f"[info] using REAL cache: {cp}", flush=True, file=sys.stderr)
    elif use_cached_real:
        real_cache = load_real_cache_for_data_source(
            game, k, args.limit, data_source
        )

    env_probe = make(game, render_mode="none")
    try:
        branch_actions = load_branch_actions(game, env_probe)
    finally:
        try:
            env_probe.close()
        except Exception:
            pass

    rows_out: List[Dict[str, Any]] = []
    for run_dir in run_dirs:
        run_id = os.path.basename(run_dir)
        trace = os.path.join(run_dir, "trace.jsonl")
        llm = _parse_trace_llm(trace)
        meta = _parse_trace_meta(trace)
        wm_path = os.path.join(run_dir, "artifacts", "wm", args.wm_file)
        tpath = os.path.join(run_dir, "data", "transitions.jsonl")

        if not os.path.isfile(wm_path):
            rows_out.append({"run_id": run_id, "game": game, "llm": llm, "error": f"missing {wm_path}"})
            continue

        if data_source == "random1000":
            try:
                transitions, session_path = load_session_transitions(game, data_source)
                seed, level_id = session_seed_level(session_path)
            except Exception as ex:
                rows_out.append({"run_id": run_id, "game": game, "llm": llm, "error": str(ex)})
                continue
        else:
            if not os.path.isfile(tpath):
                rows_out.append({"run_id": run_id, "game": game, "llm": llm, "error": f"missing {tpath}"})
                continue
            transitions = _load_transitions_jsonl(tpath)
            seed = int(meta["seed"])
            level_id = str(meta["level_id"])
            session_path = str(meta.get("session_path") or "")

        print(
            f"\n=== {game} run={run_id} model={llm} K={k} data_source={data_source} ===",
            flush=True,
            file=sys.stderr,
        )
        try:
            wm_ns = load_wm_ns(run_dir, args.wm_file)
            metrics = eval_offline_planning_nsp(
                game,
                transitions,
                branch_actions=branch_actions,
                k=k,
                seed=seed,
                level_id=level_id,
                prog=prog,
                limit=args.limit,
                real_cache=real_cache,
                wm_ns=wm_ns,
            )
        except Exception as ex:
            rows_out.append({"run_id": run_id, "game": game, "llm": llm, "error": str(ex)})
            print(f"  [error] {ex}", flush=True, file=sys.stderr)
            continue

        chosen = metrics["wm_next_state_prediction_precision_vs_real"]["overall_all_chosen_actions"]
        branch = metrics["wm_vs_real_parallel_branch_prediction"]["overall_pairwise_across_actions"]
        print(
            f"  chosen exact={chosen.get('exact_hit_rate')} ({chosen.get('exact_hits')}/{chosen.get('n_rounds_compared')})",
            flush=True,
            file=sys.stderr,
        )
        print(
            f"  branch exact={branch.get('exact_hit_rate')} ({branch.get('exact_hits')}/{branch.get('n_pairwise_compared')})",
            flush=True,
            file=sys.stderr,
        )

        row = {
            "run_id": run_id,
            "game": game,
            "llm": llm,
            "data_source": data_source,
            "session_path": session_path,
            "wm_file": args.wm_file,
            **metrics,
        }
        rows_out.append(row)

        if out_json and not args.stdout_only:
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(rows_out, f, ensure_ascii=False, indent=2)

    if args.stdout_only:
        print(json.dumps(rows_out, ensure_ascii=False, indent=2))
    else:
        if out_json:
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(rows_out, f, ensure_ascii=False, indent=2)
            print(f"\n[ok] JSON: {out_json}")
        if out_md:
            write_markdown(rows_out, out_md)
            print(f"[ok] report: {out_md}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
