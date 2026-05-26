"""
Montezuma refinement: compare K-frame REAL (ALE clone) vs WM lookahead at high-entropy timesteps,
prioritize large player_xy gaps for diagnose_wm, and save paired PNGs.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .evaluation import _safe_exec_wm
from .evaluation_singlestep import _get_real_objects
from .schemas import AgentRunConfig, Transition
from .context_budgets import (
    resolve_entropy_row_budget,
    resolve_refinement_lookahead_prompt_max_steps,
)

_LOGGER = logging.getLogger(__name__)

MONTEZUMA_ACTION_ORDER: Tuple[str, ...] = (
    "NOOP",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "FIRE",
    "LEFTFIRE",
    "RIGHTFIRE",
)


def _compact_player_xy(ent: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(ent, dict):
        return None
    if ent.get("rollout_error"):
        return None
    xy = ent.get("player_xy")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2:
        return None
    try:
        return float(xy[0]), float(xy[1])
    except (TypeError, ValueError):
        return None


def _l2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def _baseline_player_xy(transitions: List[Transition], t: int) -> Optional[Tuple[float, float]]:
    if t < 0 or t >= len(transitions):
        return None
    objs = _get_real_objects(transitions[t])
    for o in objs or []:
        if o.get("type") != "Player":
            continue
        try:
            return float(o.get("x")), float(o.get("y"))
        except (TypeError, ValueError):
            return None
    st = transitions[t].state
    if getattr(st, "player", None) and isinstance(st.player, (list, tuple)) and len(st.player) >= 2:
        try:
            return float(st.player[0]), float(st.player[1])
        except (TypeError, ValueError):
            return None
    return None


def prepare_refinement_eval_indices(
    code: str,
    transitions: List[Transition],
    *,
    entropy_row_dicts: List[Dict[str, Any]],
    store: Any,
    cfg: AgentRunConfig,
    refinement_iteration: int,
) -> Tuple[List[int], str, Dict[str, Any]]:
    """
    Returns (eval_indices for diagnose_wm, extra prompt block, meta dict).
    """
    n_trans = len(transitions)
    row_budget = max(1, resolve_entropy_row_budget(cfg, n_trans))

    if not getattr(cfg, "refinement_use_lookahead_divergence", True):
        base = sorted({int(r["t"]) for r in entropy_row_dicts if isinstance(r.get("t"), int)})
        cap = max(1, min(len(base), row_budget))
        return base[:cap], "", {"mode": "legacy_indices_only"}

    if str(cfg.game).lower() not in {"montezumarevenge"}:
        _LOGGER.info("refinement_lookahead skipped: game=%s", cfg.game)
        base = sorted({int(r["t"]) for r in entropy_row_dicts if isinstance(r.get("t"), int)})
        cap = max(1, min(len(base), row_budget))
        return base[:cap], "", {"skipped_reason": "non_montezuma_game"}

    if not entropy_row_dicts:
        return [], "", {"skipped_reason": "empty_entropy_rows"}

    _budget_cap = row_budget

    try:
        from games.registry import make
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("refinement_lookahead: games.registry import failed: %s", exc)
        base = sorted({int(r["t"]) for r in entropy_row_dicts if isinstance(r.get("t"), int)})
        return base[:_budget_cap], "", {"skipped_reason": "import_games_registry_failed"}

    try:
        from mindstudio.subgoal_montezuma.lookahead_tables import (
            build_real_one_step_branch_table,
            build_wm_one_step_branch_table,
        )
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("refinement_lookahead: lookahead_tables import failed: %s", exc)
        base = sorted({int(r["t"]) for r in entropy_row_dicts if isinstance(r.get("t"), int)})
        return base[:_budget_cap], "", {"skipped_reason": "import_lookahead_tables_failed"}

    wm_ns = _safe_exec_wm(code)
    if wm_ns is None:
        base = sorted({int(r["t"]) for r in entropy_row_dicts if isinstance(r.get("t"), int)})
        return base[:_budget_cap], "", {"skipped_reason": "wm_parse_failed"}

    init_fn = wm_ns.get("init_state")
    step_fn = wm_ns.get("step")
    if not callable(init_fn) or not callable(step_fn):
        base = sorted({int(r["t"]) for r in entropy_row_dicts if isinstance(r.get("t"), int)})
        return base[:_budget_cap], "", {"skipped_reason": "wm_missing_interface"}

    fc_len = max(1, int(getattr(cfg, "refinement_lookahead_horizon", 8)))
    noop = str(getattr(cfg, "refinement_noop_action", "NOOP"))
    budget_entropy = _budget_cap
    min_gap = float(getattr(cfg, "refinement_lookahead_min_l2_gap", 14.0))
    max_kept_prompt = max(1, resolve_refinement_lookahead_prompt_max_steps(cfg, n_trans))
    montezuma_seed = int(getattr(cfg, "refinement_montezuma_seed", 0))
    visuals = bool(getattr(cfg, "refinement_save_lookahead_visuals", True))

    entropy_ts = sorted(
        {
            int(r["t"])
            for r in entropy_row_dicts
            if isinstance(r.get("t"), int) and 0 <= int(r["t"]) < len(transitions)
        }
    )
    if not entropy_ts:
        return [], "", {"skipped_reason": "no_valid_timesteps"}

    artifacts_base = Path(str(store.artifacts_dir)) / "refinement_lookahead"
    iter_tag = f"iter{refinement_iteration:02d}_K{fc_len}"
    out_root = artifacts_base / iter_tag
    if visuals:
        out_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    env = make(str(cfg.game), render_mode=("rgb_array" if visuals else "none"))
    divergence_rows: List[Dict[str, Any]] = []

    try:
        env.reset(level_id=str(cfg.level), seed=montezuma_seed)
        actions: Sequence[str] = MONTEZUMA_ACTION_ORDER
        if callable(getattr(env, "action_space", None)):
            try:
                sp = tuple(env.action_space())
                if sp and len(sp) == len(MONTEZUMA_ACTION_ORDER):
                    actions = tuple(str(a) for a in sp)
            except Exception:
                pass

        replay_pos = 0
        for t in entropy_ts:
            while replay_pos < t:
                env.step(transitions[replay_pos].action)
                replay_pos += 1

            real_objects_snap = {"objects": list(_get_real_objects(transitions[t]) or [])}
            lives_fb: Dict[str, Any] = {}
            for ob in real_objects_snap.get("objects") or []:
                if isinstance(ob, dict) and ob.get("type") == "Player":
                    if ob.get("lives") is not None:
                        lives_fb["lives"] = ob.get("lives")
                    break

            base_xy = _baseline_player_xy(transitions, t)
            basename = f"t{t:05d}"

            wm_dir_str = ""
            real_dir_str = ""
            if visuals:
                wt = out_root / f"t{t:05d}" / "wm"
                rt = out_root / f"t{t:05d}" / "real"
                wt.mkdir(parents=True, exist_ok=True)
                rt.mkdir(parents=True, exist_ok=True)
                wm_dir_str = str(wt)
                real_dir_str = str(rt)

            try:
                real_compact, _, _rmode, rerr, _rsteps = build_real_one_step_branch_table(
                    env,
                    list(actions),
                    _LOGGER,
                    noop_action=noop,
                    fire_commit_chain_len=fc_len,
                    real_preview_frame_dir=real_dir_str or None,
                    real_preview_basename=basename if real_dir_str else "",
                )
            except Exception as ex:  # noqa: BLE001
                _LOGGER.warning("real lookahead t=%s failed: %s", t, ex)
                continue

            if rerr:
                _LOGGER.debug("real lookahead t=%s branch_err=%s", t, rerr)

            try:
                wm_compact, _, _, wm_err, _wsteps = build_wm_one_step_branch_table(
                    init_fn=init_fn,
                    step_fn=step_fn,
                    wm_ns=wm_ns,
                    actions=list(actions),
                    real_history=[],
                    real_objects_snapshot=real_objects_snap,
                    noop_action=noop,
                    fire_commit_chain_len=fc_len,
                    wm_lookahead_source="current_real_state",
                    lives_from_compact=lives_fb,
                    prog=_LOGGER,
                    wm_preview_frame_dir=wm_dir_str or None,
                    wm_preview_basename=basename if wm_dir_str else "",
                )
            except Exception as ex:  # noqa: BLE001
                _LOGGER.warning("wm lookahead t=%s failed: %s", t, ex)
                continue

            if wm_err:
                _LOGGER.debug("wm lookahead t=%s wm_err=%s", t, wm_err)

            per_act: Dict[str, Any] = {}
            gaps: List[float] = []
            mismatches_exceeding = 0
            for cand in actions:
                r_xy = _compact_player_xy(real_compact.get(cand))
                w_xy = _compact_player_xy(wm_compact.get(cand))
                delta = None
                if r_xy and w_xy:
                    delta = _l2(r_xy, w_xy)
                    gaps.append(delta)
                    if delta >= min_gap:
                        mismatches_exceeding += 1
                per_act[str(cand)] = {
                    "real_player_xy_after_K": list(r_xy) if r_xy else None,
                    "wm_player_xy_after_K": list(w_xy) if w_xy else None,
                    "l2_px": round(delta, 3) if delta is not None else None,
                    "fire_commit_chain_len_requested": fc_len,
                }

            worst = max(gaps) if gaps else 0.0
            divergence_rows.append(
                {
                    "t": t,
                    "replay_committed_before_t": replay_pos,
                    "baseline_player_xy": list(base_xy) if base_xy else None,
                    "session_action_at_t": transitions[t].action,
                    "lookahead_per_action": per_act,
                    "worst_case_l2_across_candidates_px": round(worst, 4),
                    "actions_with_gap_ge_threshold": mismatches_exceeding,
                }
            )

        divergence_rows.sort(key=lambda row: -(row.get("worst_case_l2_across_candidates_px") or 0.0))

        thr_ok = [r for r in divergence_rows if float(r.get("worst_case_l2_across_candidates_px") or 0.0) >= min_gap]
        if len(thr_ok) >= max(6, budget_entropy // 6):
            prioritized = thr_ok[:max_kept_prompt]
        else:
            prioritized = divergence_rows[:max_kept_prompt]

        filtered_indices = [int(row["t"]) for row in prioritized]
        if len(filtered_indices) < 6:
            filtered_indices = [int(row["t"]) for row in divergence_rows[: max(24, budget_entropy)]]

        block_lines = [
            "### K-frame lookahead divergence (REAL ALE hypothetical vs WM, same semantics as planner §3)",
            f"- K = `{fc_len}` frames per candidate (`{noop}` padded after primary).",
            f"- Pool: entropy-selected `{len(entropy_ts)}` timesteps (budget `{budget_entropy}` rows); ",
            "prioritized by **largest worst-case L2(real_xy, wm_xy)** over the 8 branches.",
            f"- Threshold note: `{min_gap}px` used to prefer high-gap steps when listing (not a hard filter on diagnose).",
            "",
        ]
        for row in prioritized:
            tt = int(row["t"])
            basename_row = f"t{tt:05d}"
            block_lines.append(f"#### timestep t={tt} session_action=`{transitions[tt].action}`")
            bp = row.get("baseline_player_xy")
            block_lines.append(f"- player_xy at snapshot (before K-rollout): `{bp}`")
            per = row.get("lookahead_per_action") or {}
            for cand in actions:
                if str(cand) not in per:
                    continue
                det = per[str(cand)]
                block_lines.append(
                    f"  - `{cand}`: REAL_xy={det.get('real_player_xy_after_K')} "
                    f"WM_xy={det.get('wm_player_xy_after_K')} L2={det.get('l2_px')}px"
                )
            if visuals:
                block_lines.append(
                    f"  - PNG: `{out_root}/t{tt:05d}/real/{basename_row}_pred_*.png` | "
                    f"`{out_root}/t{tt:05d}/wm/{basename_row}_pred_*.png`"
                )
            block_lines.append("")

        digest = "\n".join(block_lines).strip()
        meta = {
            "game": cfg.game,
            "level": cfg.level,
            "montezuma_seed": montezuma_seed,
            "fire_commit_chain_len_K": fc_len,
            "entropy_timesteps_requested": entropy_ts,
            "entropy_budget_rows_setting": budget_entropy,
            "min_l2_gap_px": min_gap,
            "diag_eval_timesteps_prioritized": filtered_indices,
            "divergence_json_path": str(out_root / "lookahead_divergence.json"),
            "visual_root": str(out_root) if visuals else None,
        }
        try:
            out_root.mkdir(parents=True, exist_ok=True)
            (out_root / "lookahead_divergence.json").write_text(
                json.dumps(divergence_rows, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as ex:  # noqa: BLE001
            _LOGGER.warning("failed to write lookahead_divergence.json: %s", ex)

        return filtered_indices, digest, meta

    finally:
        try:
            env.close()
        except Exception:
            pass
