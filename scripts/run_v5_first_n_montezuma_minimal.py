#!/usr/bin/env python3
"""
Quick ablation: first-N consecutive synthesis input on Montezuma with a
configurable planner LLM, skipping the `all` branch and refinement so the
run only spends LLM calls on `exp` synthesis + `exp` patch + eval.

Reuses bootstrap, session, and N from the v5 baseline (entropy-selected count).
"""
from __future__ import annotations

import json
import os
import sys
import time
import types
from typing import Any, Dict, List


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.run_v5_first_n_ablation import (  # noqa: E402
    baseline_run_dir,
    baseline_selected_count,
    session_path_from_trace,
    install_first_n_overrides,
    load_eval_summary,
    pick_rate,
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
    if getattr(cfg, "wm_direct_patch_synthesis", False):
        exp_render_kwargs["wm_api_patch_block"] = self._wm_api_patch_block(cfg)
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


def main() -> int:
    game = "montezumarevenge"
    model = os.environ.get("PLANNER_MODEL", "deepseek-ai/DeepSeek-V4-Pro")
    version = os.environ.get("VERSION_SUFFIX", "v5ds_fn")

    spec = get_game_spec(game)
    base_dir = baseline_run_dir(game)
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"baseline run not found: {base_dir}")
    session_path = session_path_from_trace(base_dir)
    if not session_path:
        raise FileNotFoundError(f"cannot resolve session_path from {base_dir}/trace.jsonl")
    n_rows = baseline_selected_count(base_dir)

    prompt_reg = PromptRegistry.default(REPO, language="en")
    agent = MindStudioAgent(repo_root=REPO, prompt_registry=prompt_reg)
    selection_mode = os.environ.get("SELECTION_MODE", "first_n").strip().lower()
    if selection_mode == "first_n":
        install_first_n_overrides(agent, n_rows)
    elif selection_mode == "entropy":
        pass  # use default high-entropy row selection
    else:
        raise ValueError(f"unknown SELECTION_MODE={selection_mode!r}; expected first_n|entropy")
    agent.generate_world_models = types.MethodType(_exp_only_generate_world_models, agent)

    cfg = build_default_config(REPO, game=game, level="default", version=version, dry_run=False)
    cfg.deepinfra_model = model
    cfg.deepinfra_timeout = int(os.environ.get("LLM_TIMEOUT", "900"))
    cfg.llm_context_window_tokens = infer_context_window(model)
    cfg.llm_reserved_output_tokens = 32768
    cfg.session_path = session_path
    cfg.prompt_language = "en"
    cfg.use_physics_spec = True
    cfg.wm_direct_patch_synthesis = False
    cfg.run_wm_patch = True
    cfg.run_wm_refinement = os.environ.get("REFINE", "off").strip().lower() in ("1", "on", "true", "yes")
    cfg.run_wm_directory_singlestep_eval = True
    cfg.bootstrap_from_run = base_dir
    cfg.tracked_types = list(spec.tracked_types)
    cfg.eval_prefix_steps = 924

    print(f"\n=== {game} {selection_mode} minimal (exp-only, no refine) ===")
    print(f"  model:      {model}")
    print(f"  baseline:   {base_dir}")
    print(f"  session:    {session_path}")
    print(f"  N rows:     {n_rows}")
    print(f"  selection:  {selection_mode}")
    print(f"  new run:    {cfg.run_id}")
    sys.stdout.flush()

    t0 = time.time()
    agent.run(cfg)
    elapsed = time.time() - t0

    new_dir = os.path.join(cfg.exp_dir, "runs", cfg.run_id)
    base_eval = load_eval_summary(base_dir)
    new_eval = load_eval_summary(new_dir)

    b_files = base_eval.get("files") or []
    n_files = new_eval.get("files") or []

    summary: Dict[str, Any] = {
        "model": model,
        "selection_mode": selection_mode,
        "refine": cfg.run_wm_refinement,
        "n_rows": n_rows,
        "baseline_run": base_dir,
        "new_run": new_dir,
        "baseline_exp_patched": pick_rate(b_files, "generate_wm_exp_patched.py"),
        "new_exp_patched": pick_rate(n_files, "generate_wm_exp_patched.py"),
        "new_exp_refined": pick_rate(n_files, "generate_wm_exp_refined.py"),
        "new_exp_raw": pick_rate(n_files, "generate_wm_exp.py"),
        "new_selected": pick_rate(n_files, "selected.py"),
        "elapsed_sec": round(elapsed, 1),
    }
    model_tag = model.split("/")[-1].replace(".", "").lower()
    out_path = os.path.join(
        REPO,
        "planning_exec_logs",
        f"v5_{selection_mode}_montezuma_{model_tag}_{cfg.run_id}.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSummary JSON: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
