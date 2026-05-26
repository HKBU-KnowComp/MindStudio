#!/usr/bin/env python3
"""
Regenerate Alien WM: exp branch only (no all, no refine), with momentum prompt
in games/alien/prompt_settings_en.txt, then run MindStudio WM planning.

Usage:
  export DEEPINFRA_API_KEY=...
  python3 scripts/run_alien_exp_momentum_wm.py
  python3 scripts/run_alien_exp_momentum_wm.py --skip-plan   # WM only
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from typing import Any, Dict, List

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.run_v5_first_n_ablation import (  # noqa: E402
    baseline_run_dir,
    session_path_from_trace,
)
from mindstudio.agent.cli_models import infer_context_window  # noqa: E402
from mindstudio.agent.context_budgets import resolve_wm_experience_json_max_chars  # noqa: E402
from mindstudio.agent.game_specs import get_game_spec  # noqa: E402
from mindstudio.agent.mindstudio_agent import (  # noqa: E402
    MindStudioAgent,
    WorldModelCandidate,
    build_default_config,
)
from mindstudio.agent.prompt_registry import PromptRegistry  # noqa: E402

GAME = "alien"
VERSION_SUFFIX = "v5_momentum_exp"
BASELINE_RUN = "20260523_161552_5d80c8a3"
DEFAULT_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo"


def _exp_only_generate_world_models(
    self, store, cfg, llm, transitions, static_map, rules
) -> List[WorldModelCandidate]:
    candidates: List[WorldModelCandidate] = []
    static_seed = self._build_static_seed(transitions)
    dynamic_rows = self._build_dynamic_records(transitions)
    exp_payload = {"static_seed": static_seed, "dynamic_records": dynamic_rows}

    wm_cap = resolve_wm_experience_json_max_chars(cfg)
    session_path = getattr(cfg, "session_path", None) or os.path.join(
        self.repo_root, "games", cfg.game, "sessions", cfg.level, "last_session.json"
    )
    physics_spec_block = (
        self._physics_spec_block(cfg, transitions) if cfg.use_physics_spec else ""
    )

    exp_branch = self._wm_branch_for_mode(cfg, "exp")
    pid = self._wm_generate_prompt_ids(cfg, exp_branch)
    exp_json, used_rows, llm_sampled_rows = self._serialize_with_budget(
        exp_payload, max_chars=wm_cap
    )
    self._persist_llm_entropy_selection(
        store,
        cfg,
        session_path=session_path,
        total_transitions=len(transitions),
        wm_experience_json_max_chars=wm_cap,
        sampled_rows=llm_sampled_rows,
    )
    store.write_json(
        "debug_generate_wm_exp_input.json",
        {
            "used_rows": used_rows if used_rows else len(dynamic_rows),
            "payload": json.loads(exp_json),
        },
    )
    exp_render_kwargs = dict(
        experiences_json=exp_json,
        physics_spec_block=physics_spec_block,
        game_setting_block=self._game_setting_block(cfg),
        **self._game_prompt_kwargs(cfg),
    )
    rendered = self.prompts.render(pid, **exp_render_kwargs)
    self._write_prompt_text(store, pid, rendered, f"10_{exp_branch.value}")
    store.log_event(
        "exp_payload",
        {
            "wm_experience_json_max_chars": wm_cap,
            "total_rows": len(dynamic_rows),
            "used_rows": used_rows if used_rows else len(dynamic_rows),
        },
    )
    store.log_event("prompt", {"prompt_id": pid, "rendered": rendered[:4000]})
    resp = llm.call_code(rendered)
    store.log_event(
        "llm_response", {"prompt_id": pid, "cleaned": resp.cleaned_text[:4000]}
    )
    code = resp.cleaned_text
    store.write_wm_code(exp_branch.value, code)
    candidates.append(
        WorldModelCandidate(
            branch=exp_branch,
            code=code,
            prompt_id=pid,
            version=self.prompts.get(pid).version,
        )
    )
    return candidates


def run_wm_synthesis(model: str) -> str:
    spec = get_game_spec(GAME)
    base_dir = os.path.join(
        REPO,
        "experiments",
        "mindstudio",
        f"{GAME}_v5_predefined",
        "runs",
        BASELINE_RUN,
    )
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"baseline run not found: {base_dir}")
    session_path = session_path_from_trace(base_dir)
    if not session_path:
        raise FileNotFoundError(f"no session_path in {base_dir}/trace.jsonl")

    prompt_reg = PromptRegistry.default(REPO, language="en")
    agent = MindStudioAgent(repo_root=REPO, prompt_registry=prompt_reg)
    agent.generate_world_models = types.MethodType(_exp_only_generate_world_models, agent)

    cfg = build_default_config(
        REPO, game=GAME, level="default", version=VERSION_SUFFIX, dry_run=False
    )
    cfg.deepinfra_model = model
    cfg.deepinfra_timeout = int(os.environ.get("LLM_TIMEOUT", "900"))
    cfg.llm_context_window_tokens = infer_context_window(model)
    cfg.llm_reserved_output_tokens = 32768
    cfg.session_path = session_path
    cfg.prompt_language = "en"
    cfg.use_physics_spec = True
    cfg.run_wm_patch = True
    cfg.run_wm_refinement = False
    cfg.run_wm_directory_singlestep_eval = True
    cfg.bootstrap_from_run = base_dir
    cfg.tracked_types = list(spec.tracked_types)
    cfg.eval_prefix_steps = 924
    cfg.holdout_session_path = None

    print(f"\n=== Alien exp-only momentum WM ===")
    print(f"  model:     {model}")
    print(f"  baseline:  {base_dir}")
    print(f"  session:   {session_path}")
    print(f"  version:   {VERSION_SUFFIX}")
    print(f"  run_id:    {cfg.run_id}")
    sys.stdout.flush()

    t0 = time.time()
    result = agent.run(cfg)
    elapsed = time.time() - t0
    run_dir = os.path.join(cfg.exp_dir, "runs", cfg.run_id)
    wm_path = os.path.join(run_dir, "artifacts", "wm", "selected.py")
    print(f"\nWM done in {elapsed:.0f}s")
    print(f"  run_dir:  {run_dir}")
    print(f"  branch:   {result.get('best_branch')}")
    print(f"  wm_path:  {wm_path}")
    if not os.path.isfile(wm_path):
        raise FileNotFoundError(f"selected.py missing: {wm_path}")
    return wm_path


def run_planning(wm_path: str, model: str) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(REPO, "planning_exec_logs", f"alien_momentum_exp_{ts}")
    os.makedirs(log_dir, exist_ok=True)
    run_log = os.path.join(log_dir, "run.log")

    cmd = [
        sys.executable,
        "-W",
        "ignore",
        "-c",
        "import sys; sys.path.insert(0, %r); from mindstudio.subgoal_montezuma import run as _r; sys.exit(_r.main())"
        % REPO,
        "--game",
        "alien",
        "--max-real-steps",
        "300",
        "--seed",
        "0",
        "--language",
        "en",
        "--llm-model",
        model,
        "--lookahead-mode",
        "wm",
        "--wm-backend",
        "exec_py",
        "--wm-path",
        wm_path,
        "--wm-lookahead-source",
        "current_real_state",
        "--compared-to-real",
        "--wm-real-branch-compare",
        "--save-llm-prompts",
        "--log-dir",
        log_dir,
    ]
    print(f"\n=== MindStudio WM planning ===")
    print(f"  log_dir: {log_dir}")
    print(f"  wm:      {wm_path}")
    sys.stdout.flush()

    with open(run_log, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"planning failed exit={proc.returncode}; see {run_log}")

    js = sorted(
        f for f in os.listdir(log_dir) if f.startswith("subgoal_exec_") and f.endswith(".json")
    )
    if not js:
        raise FileNotFoundError(f"no subgoal_exec json in {log_dir}")
    return os.path.join(log_dir, js[-1])


def summarize_plan(json_path: str) -> Dict[str, Any]:
    d = json.loads(open(json_path, encoding="utf-8").read())
    sm = d.get("success_metrics") or {}
    wnp = (d.get("wm_next_state_prediction_precision_vs_real") or {}).get(
        "overall_all_chosen_actions"
    ) or {}
    wbr = (d.get("wm_vs_real_parallel_branch_prediction") or {}).get(
        "overall_pairwise_across_actions"
    ) or {}
    r0 = (d.get("results") or [{}])[0]
    return {
        "json": json_path,
        "egg_ratio": sm.get("metric_value"),
        "reward": sm.get("total_reward"),
        "steps": sm.get("committed_steps"),
        "plan_ok": r0.get("planning_success"),
        "exit": r0.get("execution_exit_reason") or d.get("execution_exit_reason"),
        "chosen_nsp": wnp.get("exact_hit_rate"),
        "chosen_n": wnp.get("n_rounds_compared"),
        "branch_nsp": wbr.get("exact_hit_rate"),
        "branch_n": wbr.get("n_pairwise_compared"),
    }


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-wm", action="store_true")
    p.add_argument("--skip-plan", action="store_true")
    p.add_argument("--wm-path", default=os.environ.get("WM_PY_PATH", "").strip() or None)
    p.add_argument("--model", default=os.environ.get("PLANNER_MODEL", DEFAULT_MODEL))
    args = p.parse_args()

    wm_path = args.wm_path
    if not args.skip_wm:
        wm_path = run_wm_synthesis(args.model)
    elif not wm_path:
        print("--skip-wm requires --wm-path or WM_PY_PATH", file=sys.stderr)
        return 2

    summary: Dict[str, Any] = {"wm_path": wm_path}
    if not args.skip_plan:
        json_path = run_planning(wm_path, args.model)
        summary["plan"] = summarize_plan(json_path)

    out_path = os.path.join(REPO, "planning_exec_logs", "alien_momentum_exp_latest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
