#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v5 ablation: direct-patch WM synthesis (patch API inlined in generate prompt).

Reuses the same session + static/rules/transitions as an existing v5_predefined baseline run,
then synthesizes generate_wm_exp_direct / generate_wm_all_direct without a separate patch step.

Usage:
  export DEEPINFRA_API_KEY=...
  python3 scripts/run_v5_direct_patch_ablation.py
  python3 scripts/run_v5_direct_patch_ablation.py --games alien montezuma
  python3 scripts/run_v5_direct_patch_ablation.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, Dict, Optional


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# v5 baseline runs (same data as FINAL_REPORT_v2)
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
    run_id = V5_BASELINE_RUNS[game]
    return os.path.join(
        repo_root(),
        "experiments",
        "mindstudio",
        f"{game}_{VERSION_SUFFIX}",
        "runs",
        run_id,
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


def load_eval_summary(run_dir: str) -> Dict[str, Any]:
    p = os.path.join(run_dir, "data", "evaluation_singlestep.json")
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pick_rate(files: list, name: str) -> Optional[float]:
    for row in files or []:
        if row.get("file") == name:
            v = row.get("player_selected_hit_rate")
            return float(v) if v is not None else None
    return None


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

    prompt_reg = PromptRegistry.default(repo_root(), language="en")
    agent = MindStudioAgent(repo_root=repo_root(), prompt_registry=prompt_reg)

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
    cfg.wm_direct_patch_synthesis = True
    cfg.run_wm_patch = False
    cfg.run_wm_refinement = False
    cfg.run_wm_directory_singlestep_eval = not dry_run
    cfg.bootstrap_from_run = base_dir
    cfg.tracked_types = list(spec.tracked_types)
    cfg.eval_prefix_steps = 924 if game == "montezumarevenge" else (600 if game == "assault" else 500)

    print(f"\n=== {game} direct-patch ablation ===")
    print(f"  baseline: {base_dir}")
    print(f"  session:  {session_path}")
    print(f"  new run:  {cfg.run_id}")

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
    baseline_eval = load_eval_summary(base_dir)
    direct_eval = load_eval_summary(new_dir) if ok else {}

    def summarize(eval_doc: Dict[str, Any], prefix: str) -> Dict[str, Optional[float]]:
        files = eval_doc.get("files") or []
        return {
            f"{prefix}_exp": pick_rate(files, f"generate_wm_{prefix}_patched.py" if prefix == "baseline" else "generate_wm_exp_direct.py"),
            f"{prefix}_all": pick_rate(files, f"generate_wm_all_patched.py" if prefix == "baseline" else "generate_wm_all_direct.py"),
            f"{prefix}_selected": pick_rate(files, "selected.py"),
        }

    # baseline patched rates (two-step pipeline)
    b_files = baseline_eval.get("files") or []
    baseline = {
        "exp_patched": pick_rate(b_files, "generate_wm_exp_patched.py"),
        "all_patched": pick_rate(b_files, "generate_wm_all_patched.py"),
        "selected": pick_rate(b_files, "selected.py"),
    }
    d_files = direct_eval.get("files") or []
    direct = {
        "exp_direct": pick_rate(d_files, "generate_wm_exp_direct.py"),
        "all_direct": pick_rate(d_files, "generate_wm_all_direct.py"),
        "selected": pick_rate(d_files, "selected.py"),
    }

    row = {
        "game": game,
        "ok": ok,
        "error": err,
        "baseline_run": base_dir,
        "direct_run": new_dir,
        "baseline": baseline,
        "direct": direct,
        "result": result,
    }
    print(f"  baseline selected NSP: {baseline.get('selected')}")
    print(f"  direct   selected NSP: {direct.get('selected')}")
    return row


def write_report(rows: list, out_path: str) -> None:
    lines = [
        "# v5 Ablation: Two-Step (synth→patch) vs Direct-Patch Synthesis",
        "",
        "Same session + bootstrapped static/rules/transitions from v5 baseline runs.",
        "Direct mode: `generate_wm_*_direct_v1` prompts, no separate `patch_wm_utils` call, no refine.",
        "",
        "## Comparison table (player_selected_hit_rate)",
        "",
        "| Game | baseline exp+patch | baseline all+patch | baseline selected | direct exp | direct all | direct selected |",
        "|------|-------------------|---------------------|-------------------|------------|------------|-----------------|",
    ]
    for r in rows:
        b = r.get("baseline") or {}
        d = r.get("direct") or {}
        def fmt(v):
            if v is None:
                return "—"
            return f"{v:.4f}"

        lines.append(
            f"| {r['game']} | {fmt(b.get('exp_patched'))} | {fmt(b.get('all_patched'))} | "
            f"{fmt(b.get('selected'))} | {fmt(d.get('exp_direct'))} | {fmt(d.get('all_direct'))} | "
            f"{fmt(d.get('selected'))} |"
        )

    lines.extend(["", "## Run directories", ""])
    for r in rows:
        status = "OK" if r.get("ok") else f"FAIL: {r.get('error')}"
        lines.append(f"- **{r['game']}** ({status})")
        lines.append(f"  - baseline: `{r.get('baseline_run')}`")
        lines.append(f"  - direct:   `{r.get('direct_run')}`")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport written: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="v5 direct-patch WM synthesis ablation")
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
            "v5_ablation_direct_patch_report.md",
        ),
    )
    args = parser.parse_args()

    if not args.dry_run and not os.environ.get("DEEPINFRA_API_KEY"):
        print("[ERROR] DEEPINFRA_API_KEY not set (use --dry-run to test wiring)", file=sys.stderr)
        return 1

    rows = []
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
