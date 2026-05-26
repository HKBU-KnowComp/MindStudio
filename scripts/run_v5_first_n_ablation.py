#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v5 ablation: first-N-consecutive vs entropy-selected WM synthesis input.

For each game we re-run the v5_predefined pipeline using the same session
and bootstrapped static/rules/transitions as the existing v5 baseline run,
but the dynamic_records fed to WM synthesis (and refinement) are forced to
be the first N consecutive transitions, where N == baseline's
entropy_selected.json["selected_count"].

The eval split is kept as the baseline's entropy-selected timesteps (copied
via bootstrap) so the comparison is apples-to-apples on the same eval set;
only the synthesis-input row selection method changes.

Usage:
  export DEEPINFRA_API_KEY=...
  python3 scripts/run_v5_first_n_ablation.py
  python3 scripts/run_v5_first_n_ablation.py --games skiing assault
  python3 scripts/run_v5_first_n_ablation.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


V5_BASELINE_RUNS: Dict[str, str] = {
    "skiing": "20260523_122358_3a107c6a",
    "assault": "20260523_160504_bf7798b9",
    "alien": "20260523_161552_5d80c8a3",
    "montezumarevenge": "20260523_162556_c70306c3",
}

DEFAULT_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo"
VERSION_SUFFIX = "v5_predefined"


def repo_root() -> str:
    return REPO


def baseline_run_dir(game: str) -> str:
    return os.path.join(
        repo_root(),
        "experiments",
        "mindstudio",
        f"{game}_{VERSION_SUFFIX}",
        "runs",
        V5_BASELINE_RUNS[game],
    )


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
            cfg = (ev.get("payload") or {}).get("config") or {}
            sp = cfg.get("session_path")
            if sp and os.path.isfile(sp):
                return sp
    return None


def baseline_selected_count(base_dir: str) -> int:
    p = os.path.join(base_dir, "data", "entropy_selected.json")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    n = int(d.get("selected_count") or 0)
    if n <= 0:
        raise ValueError(f"baseline entropy_selected count not positive: {p}")
    return n


def load_eval_summary(run_dir: str) -> Dict[str, Any]:
    p = os.path.join(run_dir, "data", "evaluation_singlestep.json")
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pick_rate(files: List[Dict[str, Any]], name: str) -> Optional[float]:
    for row in files or []:
        if row.get("file") == name:
            v = row.get("player_selected_hit_rate")
            return float(v) if v is not None else None
    return None


def install_first_n_overrides(agent: Any, n_rows: int) -> None:
    """
    Force the agent's WM synthesis (and refinement) row selection to be the
    first N consecutive transitions, regardless of entropy budget.

    Also disable persistence of `entropy_selected.json` so the bootstrapped
    baseline file remains intact and the eval split keeps using baseline's
    entropy timesteps.
    """

    def _serialize_first_n(payload: Dict[str, Any], max_chars: int):
        compact = agent._compact_payload(payload)
        rows = compact.get("dynamic_records")
        if not isinstance(rows, list):
            text = json.dumps(compact, ensure_ascii=False)
            return text, 0, []
        sampled = list(rows[: max(0, int(n_rows))])
        new_payload = dict(compact)
        new_payload["dynamic_records"] = sampled
        text = json.dumps(new_payload, ensure_ascii=False)
        return text, len(sampled), list(sampled)

    def _select_first_n(rows: List[Dict[str, Any]], budget: int) -> List[Dict[str, Any]]:
        b = max(0, int(budget))
        return list(rows[: min(b, len(rows))])

    def _noop_persist(*args: Any, **kwargs: Any) -> None:
        return None

    agent._serialize_with_budget = _serialize_first_n
    agent._select_high_entropy_rows = _select_first_n
    agent._persist_llm_entropy_selection = _noop_persist


def run_game(game: str, *, model: str, dry_run: bool, llm_timeout: int) -> Dict[str, Any]:
    sys.path.insert(0, repo_root())
    from mindstudio.agent.game_specs import get_game_spec
    from mindstudio.agent.cli_models import infer_context_window
    from mindstudio.agent.mindstudio_agent import MindStudioAgent, build_default_config
    from mindstudio.agent.prompt_registry import PromptRegistry

    spec = get_game_spec(game)
    base_dir = baseline_run_dir(game)
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"baseline run not found: {base_dir}")

    session_path = session_path_from_trace(base_dir)
    if not session_path:
        raise FileNotFoundError(f"cannot resolve session_path from {base_dir}/trace.jsonl")

    n_rows = baseline_selected_count(base_dir)

    prompt_reg = PromptRegistry.default(repo_root(), language="en")
    agent = MindStudioAgent(repo_root=repo_root(), prompt_registry=prompt_reg)
    install_first_n_overrides(agent, n_rows)

    cfg = build_default_config(
        repo_root(), game=game, level="default", version=VERSION_SUFFIX, dry_run=dry_run
    )
    cfg.deepinfra_model = model
    cfg.deepinfra_timeout = llm_timeout
    cfg.llm_context_window_tokens = infer_context_window(model)
    cfg.llm_reserved_output_tokens = 32768
    cfg.session_path = session_path
    cfg.prompt_language = "en"
    cfg.use_physics_spec = True
    # Match the original v5 baseline pipeline exactly: two-step synth → patch + refinement.
    cfg.wm_direct_patch_synthesis = False
    cfg.run_wm_patch = True
    cfg.run_wm_refinement = True
    cfg.run_wm_directory_singlestep_eval = not dry_run
    cfg.bootstrap_from_run = base_dir
    cfg.tracked_types = list(spec.tracked_types)
    cfg.eval_prefix_steps = 924 if game == "montezumarevenge" else (600 if game == "assault" else 500)

    print(f"\n=== {game} first-N-consecutive ablation ===")
    print(f"  baseline:   {base_dir}")
    print(f"  session:    {session_path}")
    print(f"  N rows:     {n_rows}")
    print(f"  new run:    {cfg.run_id}")

    try:
        result = agent.run(cfg)
        ok = True
        err = None
    except Exception as e:
        traceback.print_exc()
        result = None
        ok = False
        err = str(e)

    new_dir = os.path.join(cfg.exp_dir, "runs", cfg.run_id)
    base_eval = load_eval_summary(base_dir)
    new_eval = load_eval_summary(new_dir) if ok else {}

    b_files = base_eval.get("files") or []
    n_files = new_eval.get("files") or []

    keys = (
        "generate_wm_exp_patched.py",
        "generate_wm_all_patched.py",
        "generate_wm_exp_refined.py",
        "generate_wm_all_refined.py",
        "selected.py",
    )
    baseline = {k: pick_rate(b_files, k) for k in keys}
    firstn = {k: pick_rate(n_files, k) for k in keys}

    row = {
        "game": game,
        "ok": ok,
        "error": err,
        "n_rows": n_rows,
        "baseline_run": base_dir,
        "firstn_run": new_dir,
        "baseline": baseline,
        "firstn": firstn,
        "result": result,
    }
    print(f"  baseline selected NSP: {baseline.get('selected.py')}")
    print(f"  first-N selected NSP:  {firstn.get('selected.py')}")
    return row


def write_report(rows: List[Dict[str, Any]], out_path: str) -> None:
    def fmt(v: Optional[float]) -> str:
        return "—" if v is None else f"{v:.4f}"

    lines = [
        "# v5 Ablation: First-N-Consecutive vs Entropy-Selected WM Synthesis Input",
        "",
        "Same session + bootstrapped static / rules / transitions / entropy_selected.json",
        "from v5 baseline runs. Pipeline: two-step (synth → patch) + refinement,",
        "identical to baseline. Only difference: WM synthesis input rows are the",
        "**first N consecutive** transitions (N == baseline's entropy_selected.selected_count),",
        "instead of the entropy-selected N transitions.",
        "",
        "Eval split is the baseline's entropy-selected timesteps (preserved via bootstrap +",
        "no overwrite of entropy_selected.json), so eval is apples-to-apples on the same",
        "held-out timesteps; only the WM synthesis input changes.",
        "",
        "## Comparison table (player_selected_hit_rate)",
        "",
        "| Game | N | base exp+patch | base all+patch | base exp_ref | base all_ref | base sel | f-N exp+patch | f-N all+patch | f-N exp_ref | f-N all_ref | **f-N sel** | Δ sel |",
        "|------|---|----------------|----------------|--------------|--------------|----------|---------------|---------------|-------------|-------------|-------------|-------|",
    ]
    for r in rows:
        b = r["baseline"]
        n = r["firstn"]
        delta_str = "—"
        bs = b.get("selected.py")
        ns = n.get("selected.py")
        if bs is not None and ns is not None:
            delta_str = f"{ns - bs:+.4f}"
        lines.append(
            f"| {r['game']} | {r['n_rows']} | "
            f"{fmt(b.get('generate_wm_exp_patched.py'))} | {fmt(b.get('generate_wm_all_patched.py'))} | "
            f"{fmt(b.get('generate_wm_exp_refined.py'))} | {fmt(b.get('generate_wm_all_refined.py'))} | "
            f"{fmt(bs)} | "
            f"{fmt(n.get('generate_wm_exp_patched.py'))} | {fmt(n.get('generate_wm_all_patched.py'))} | "
            f"{fmt(n.get('generate_wm_exp_refined.py'))} | {fmt(n.get('generate_wm_all_refined.py'))} | "
            f"**{fmt(ns)}** | {delta_str} |"
        )

    lines.extend(["", "## Run directories", ""])
    for r in rows:
        status = "OK" if r.get("ok") else f"FAIL: {r.get('error')}"
        lines.append(f"- **{r['game']}** ({status}, N={r['n_rows']})")
        lines.append(f"  - baseline:    `{r.get('baseline_run')}`")
        lines.append(f"  - first-N run: `{r.get('firstn_run')}`")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport written: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="v5 first-N-consecutive WM synthesis ablation")
    parser.add_argument(
        "--games",
        nargs="+",
        default=list(V5_BASELINE_RUNS.keys()),
        choices=list(V5_BASELINE_RUNS.keys()),
    )
    parser.add_argument("--llm-model", default=os.environ.get("PLANNER_MODEL", DEFAULT_MODEL))
    parser.add_argument("--llm-timeout", type=int, default=int(os.environ.get("LLM_TIMEOUT", "900")))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--report",
        default=os.path.join(
            repo_root(),
            "planning_exec_logs",
            "v5_ablation_first_n_report.md",
        ),
    )
    args = parser.parse_args()

    if not args.dry_run and not os.environ.get("DEEPINFRA_API_KEY"):
        print("[ERROR] DEEPINFRA_API_KEY not set (use --dry-run to test wiring)", file=sys.stderr)
        return 1

    rows: List[Dict[str, Any]] = []
    for game in args.games:
        rows.append(
            run_game(
                game,
                model=args.llm_model,
                dry_run=args.dry_run,
                llm_timeout=args.llm_timeout,
            )
        )

    write_report(rows, args.report)
    failed = [r["game"] for r in rows if not r.get("ok")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
