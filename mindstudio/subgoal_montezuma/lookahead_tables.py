from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
from mindstudio.subgoal_montezuma.llm_wm import LLMWorldModel, compact_from_llm_wm_state
from mindstudio.subgoal_montezuma.wm_preview_png import save_exec_py_wm_state_to_png

_FIRE_FAMILY_ACTIONS = frozenset({"FIRE", "LEFTFIRE", "RIGHTFIRE"})


def montezuma_ale(env: Any) -> Optional[Any]:
    oc = getattr(env, "_oc", None)
    if oc is None:
        return None
    gym_env = getattr(oc, "_env", None)
    if gym_env is None:
        return None
    root = getattr(gym_env, "unwrapped", gym_env)
    ale = getattr(root, "ale", None)
    if ale is not None:
        return ale
    inner = getattr(gym_env, "env", None)
    if inner is not None:
        inner2 = getattr(inner, "env", None)
        if inner2 is not None:
            return getattr(inner2, "ale", None)
    return None


def ale_snapshot_modes(ale: Any) -> Tuple[str, Any]:
    if callable(getattr(ale, "cloneSystemState", None)):
        return "system", ale.cloneSystemState()
    if callable(getattr(ale, "cloneState", None)):
        return "ram", ale.cloneState()
    raise RuntimeError("ALE 不支持 cloneSystemState/cloneState，无法做无损一步分支预览")


def ale_restore_modes(ale: Any, mode: str, snapshot: Any) -> None:
    if mode == "system":
        if not callable(getattr(ale, "restoreSystemState", None)):
            raise RuntimeError("缺少 restoreSystemState")
        ale.restoreSystemState(snapshot)
        return
    if mode == "ram":
        if not callable(getattr(ale, "restoreState", None)):
            raise RuntimeError("缺少 restoreState")
        ale.restoreState(snapshot)
        return
    raise RuntimeError(f"unknown snapshot mode: {mode}")


def ale_snapshot_restore_reliable(ale: Any) -> bool:
    """MontezumaRevenge 上 system 快照可无损恢复；Alien/Assault/Skiing 等 v4 常为 False。"""
    if not callable(getattr(ale, "cloneSystemState", None)) or not callable(
        getattr(ale, "restoreSystemState", None)
    ):
        return False
    try:
        before = ale.getScreenRGB()
        snap = ale.cloneSystemState()
        ale.act(0)
        ale.restoreSystemState(snap)
        after = ale.getScreenRGB()
        import numpy as np

        return bool(np.array_equal(np.asarray(before), np.asarray(after)))
    except Exception:
        return False


def replay_real_env_checkpoint(
    env: Any,
    *,
    seed: Optional[int],
    level_id: Optional[str],
    noop_action: str,
    prefix_actions: Sequence[str],
    prime_noop: bool,
    prog: logging.Logger,
) -> None:
    """reset + 可选开局 NOOP + 重放已提交动作，对齐真机 committed 轨迹（用于 ALE 快照不可恢复的游戏）。"""
    kwargs: Dict[str, Any] = {}
    if level_id is not None:
        kwargs["level_id"] = level_id
    if seed is not None:
        kwargs["seed"] = seed
    try:
        env.reset(**kwargs)
    except TypeError:
        env.reset(seed=seed)
    if prime_noop:
        try:
            env.step(noop_action)
        except Exception as ex:
            prog.warning("replay checkpoint: prime noop failed: %s", ex)
    for a in prefix_actions:
        env.step(a)


def _run_env_micro_rollout(
    env: Any,
    micro: List[str],
    *,
    after_step: Optional[Any] = None,
) -> Tuple[float, bool, bool, bool, bool, int, float]:
    accumulated_reward = 0.0
    terminated_rollout_any = False
    truncated_rollout_any = False
    steps_done = 0
    last_term = False
    last_trunc = False
    last_r = 0.0
    for step_i, ma in enumerate(micro):
        _st, r, terminated, truncated, _info = env.step(ma)
        steps_done += 1
        accumulated_reward += float(r)
        last_r = float(r)
        last_term, last_trunc = bool(terminated), bool(truncated)
        terminated_rollout_any |= bool(terminated)
        truncated_rollout_any |= bool(truncated)
        if after_step is not None:
            try:
                after_step(step_i, ma)
            except Exception:
                pass
        if terminated or truncated:
            break
    return (
        accumulated_reward,
        terminated_rollout_any,
        truncated_rollout_any,
        last_term,
        last_trunc,
        steps_done,
        last_r,
    )


def _save_real_branch_preview_png(
    env: Any,
    cand: str,
    real_preview_frame_dir: Optional[str],
    real_preview_basename: str,
    prog: logging.Logger,
) -> None:
    """Save §3 hypothetical branch terminal frame (same instant as REAL_compact_after)."""
    if real_preview_frame_dir and (real_preview_basename or "").strip():
        png_path = os.path.join(
            real_preview_frame_dir,
            f"{real_preview_basename.strip()}_pred_{rpe._safe_frame_token(cand)}.png",
        )
        rpe._save_frame_png(env, png_path, prog)


def micro_actions_for_fire_commit(primary: str, noop: str, chain_len: int) -> List[str]:
    """兼容保留：当启用 K 帧时返回连续按住主动作（hold）。"""
    n = max(1, int(chain_len))
    if n <= 1 or primary not in _FIRE_FAMILY_ACTIONS:
        return [primary]
    return [primary] * n


def micro_actions_for_branch_preview(primary: str, noop: str, chain_len: int) -> List[str]:
    """Hypothetical 分支表：`chain_len>1` 时每个候选为「该动作连续按住 chain_len 帧」。
    §3 compact 为该微序列**最后一帧**；`chain_len<=1` 时退化为单步 preview。"""
    n = max(1, int(chain_len))
    if n <= 1:
        return [primary]
    return [primary] * n


def micro_actions_for_real_commit(
    primary: str,
    noop: str,
    chain_len: int,
    *,
    montezuma_style: bool,
) -> List[str]:
    """真机提交微序列：与 §3 预览一致，采用动作连续按住（hold）K 帧。"""
    if montezuma_style:
        return micro_actions_for_branch_preview(primary, noop, chain_len)
    return micro_actions_for_branch_preview(primary, noop, chain_len)


def normalize_player_xy_tuple(xy: Any) -> Optional[Tuple[int, int]]:
    if xy is None:
        return None
    try:
        if len(xy) != 2:
            return None
        return (int(xy[0]), int(xy[1]))
    except Exception:
        return None


def finalize_wm_next_state_precision_report(
    buckets: Dict[str, Dict[str, int]],
    *,
    skips: Dict[str, int],
    fire_commit_chain_len: int,
) -> Dict[str, Any]:
    """
    buckets: action -> {"n": int, "exact_hits": int} ，含聚合键 "__ALL__"
    """
    overall = buckets.get("__ALL__", {"n": 0, "exact_hits": 0})
    on = max(0, int(overall.get("n", 0)))
    oh = max(0, int(overall.get("exact_hits", 0)))
    by_action: Dict[str, Any] = {}
    rates_for_mean: List[float] = []
    for act in sorted(buckets.keys()):
        if act == "__ALL__":
            continue
        row = buckets[act]
        n = max(0, int(row.get("n", 0)))
        hits = max(0, int(row.get("exact_hits", 0)))
        r = float(hits) / float(n) if n else 0.0
        by_action[act] = {"n_rounds_compared": n, "exact_hits": hits, "exact_hit_rate": r}
        if n > 0:
            rates_for_mean.append(r)
    uw_mean = float(sum(rates_for_mean)) / float(len(rates_for_mean)) if rates_for_mean else 0.0
    return {
        "definition_zh": (
            "仅在 --lookahead-mode wm 且当拍跑了 WM 前瞻、且无 branch_err 时统计。"
            "当 --fire-commit-chain-len K>1：**§3 各候选预览**为「同一主动作连续按住 K 帧」末帧 WM player_xy。"
            "真机提交与预览采用同一 hold 语义，对所有动作均比较末帧 player_xy；二元组完全一致为命中。"
        ),
        "fire_commit_chain_len": int(fire_commit_chain_len),
        "skipped_rounds_counters": dict(skips),
        "overall_all_chosen_actions": {
            "n_rounds_compared": on,
            "exact_hits": oh,
            "exact_hit_rate": float(oh) / float(on) if on else 0.0,
        },
        "by_primary_action": by_action,
        "unweighted_mean_exact_hit_rate_across_actions_with_samples": uw_mean,
    }


def finalize_wm_real_branch_compare_report(
    buckets: Dict[str, Dict[str, int]],
    *,
    skips: Dict[str, int],
    fire_commit_chain_len: int,
    rounds_all_eight_exact: int,
    rounds_full_eight_pairs: int,
) -> Dict[str, Any]:
    """
    buckets: action -> {"n","exact_hits"} ，含 "__ALL__"；每轮每个可比较动作各计一次。
    """
    overall = buckets.get("__ALL__", {"n": 0, "exact_hits": 0})
    on = max(0, int(overall.get("n", 0)))
    oh = max(0, int(overall.get("exact_hits", 0)))
    by_action: Dict[str, Any] = {}
    rates_for_mean: List[float] = []
    for act in sorted(buckets.keys()):
        if act == "__ALL__":
            continue
        row = buckets[act]
        n = max(0, int(row.get("n", 0)))
        hits = max(0, int(row.get("exact_hits", 0)))
        r = float(hits) / float(n) if n else 0.0
        by_action[act] = {"n_pairwise_compared": n, "exact_hits": hits, "exact_hit_rate": r}
        if n > 0:
            rates_for_mean.append(r)
    uw_mean = float(sum(rates_for_mean)) / float(len(rates_for_mean)) if rates_for_mean else 0.0
    re = max(0, int(rounds_all_eight_exact))
    rf = max(0, int(rounds_full_eight_pairs))
    return {
        "definition_zh": (
            "仅 --lookahead-mode wm 且启用 --wm-real-branch-compare：WM 前瞻 branch 成功后，"
            "对同一真机局面用 ALE 快照再走一遍与各候选动作的 REAL 预览；"
            "当 --fire-commit-chain-len K>1 时，预览上各候选皆为「该动作连续按住 K 帧」后的紧凑状态。"
            "将每个动作的 WM player_xy 与 REAL player_xy 二元组逐项比较。"
        ),
        "fire_commit_chain_len": int(fire_commit_chain_len),
        "skipped_rounds_counters": dict(skips),
        "overall_pairwise_across_actions": {
            "n_pairwise_compared": on,
            "exact_hits": oh,
            "exact_hit_rate": float(oh) / float(on) if on else 0.0,
        },
        "by_action": by_action,
        "unweighted_mean_exact_hit_rate_across_actions_with_samples": uw_mean,
        "rounds_with_all_actions_pairable": rf,
        "rounds_all_actions_exact_match": re,
        "round_all_actions_exact_rate": float(re) / float(rf) if rf else 0.0,
    }


def build_real_one_step_branch_table(
    env: Any,
    actions: List[str],
    prog: logging.Logger,
    *,
    noop_action: str,
    fire_commit_chain_len: int,
    real_preview_frame_dir: Optional[str] = None,
    real_preview_basename: str = "",
    replay_seed: Optional[int] = None,
    replay_level_id: Optional[str] = None,
    replay_prefix_actions: Optional[Sequence[str]] = None,
    replay_prime_noop: bool = True,
    branch_env: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, int]:
    """
    在当前真机状态下，对每个候选动作做 hypothetical rollout（``chain_len>1``：该候选动作连续按住 ``chain_len`` 帧），最后恢复状态。
    返回 (compact_by_action, full_rollout_by_action, snapshot_mode, error_or_empty, speculative_env_steps)

    Alien/Assault/Skiing 等 Gymnasium v4 上 ALE system 快照 restore 不可靠，需传 ``replay_seed`` +
    ``replay_prefix_actions``（本拍已提交微动作序列），用 reset+重放代替快照。
    若提供 ``branch_env``（独立 preview 环境），分支预览只在 preview 上 reset，**不触碰**主 ``env``。
    """
    ale = montezuma_ale(env)
    prefix = list(replay_prefix_actions or [])
    use_replay = replay_seed is not None and (
        ale is None or not ale_snapshot_restore_reliable(ale)
    )
    work_env = branch_env if (use_replay and branch_env is not None) else env

    compact: Dict[str, Any] = {}
    full_table: Dict[str, Any] = {}
    speculative_steps = 0
    fc_len = max(1, int(fire_commit_chain_len))
    capture_env = env

    def _fill_branch_row(cand: str, micro: List[str], steps_done: int, accumulated_reward: float, last_r: float,
                         terminated_rollout_any: bool, truncated_rollout_any: bool,
                         last_term: bool, last_trunc: bool) -> None:
        compact[cand] = rpe._compact_real_env_state(capture_env)
        full_table[cand] = {
            "REAL_compact_after": compact[cand],
            "REAL_full_objects_after": rpe._real_env_all_objects_snapshot(capture_env),
            "reward_rollout_sum": accumulated_reward,
            "reward_final_step_only": float(last_r),
            "terminated_rollout_any": terminated_rollout_any,
            "truncated_rollout_any": truncated_rollout_any,
            "terminated_final_step_only": bool(last_term),
            "truncated_final_step_only": bool(last_trunc),
            "micro_actions_simulated": list(micro[:steps_done]),
            "fire_commit_chain_len_requested": fc_len,
        }

    if use_replay:
        capture_env = work_env
        if branch_env is not None:
            prog.info(
                "real_lookahead: preview_env reset(seed=%s)+重放 %s 步（主 env 不 reset）",
                replay_seed,
                len(prefix),
            )
        else:
            prog.info(
                "real_lookahead: ALE restore 不可靠，改用 reset(seed=%s)+重放 %s 步已提交动作",
                replay_seed,
                len(prefix),
            )
        for cand in actions:
            try:
                replay_real_env_checkpoint(
                    work_env,
                    seed=replay_seed,
                    level_id=replay_level_id,
                    noop_action=noop_action,
                    prefix_actions=prefix,
                    prime_noop=bool(replay_prime_noop),
                    prog=prog,
                )
                micro = micro_actions_for_branch_preview(cand, noop_action, fc_len)
                (
                    accumulated_reward,
                    terminated_rollout_any,
                    truncated_rollout_any,
                    last_term,
                    last_trunc,
                    steps_done,
                    last_r,
                ) = _run_env_micro_rollout(work_env, micro)
                speculative_steps += steps_done
                _save_real_branch_preview_png(
                    capture_env, cand, real_preview_frame_dir, real_preview_basename, prog
                )
                _fill_branch_row(
                    cand,
                    micro,
                    steps_done,
                    accumulated_reward,
                    last_r,
                    terminated_rollout_any,
                    truncated_rollout_any,
                    last_term,
                    last_trunc,
                )
            except Exception as ex:
                prog.warning("real lookahead branch %s failed (replay): %s", cand, ex)
                compact[cand] = {"rollout_error": str(ex)}
                full_table[cand] = {"rollout_error": str(ex)}
        if branch_env is None:
            try:
                replay_real_env_checkpoint(
                    env,
                    seed=replay_seed,
                    level_id=replay_level_id,
                    noop_action=noop_action,
                    prefix_actions=prefix,
                    prime_noop=bool(replay_prime_noop),
                    prog=prog,
                )
            except Exception as ex:
                return compact, full_table, "replay_reset", f"重放恢复 committed 状态失败: {ex}", speculative_steps
        return compact, full_table, "replay_reset", "", speculative_steps

    if ale is None:
        return {}, {}, "", "无法取得底层 ALE（需要 OCAtari 包装）", 0
    try:
        mode, snap0 = ale_snapshot_modes(ale)
    except Exception as ex:
        return {}, {}, "", f"ALE clone 失败: {ex}", 0

    t0 = int(getattr(env, "_t", 0))
    for cand in actions:
        try:
            ale_restore_modes(ale, mode, snap0)
            setattr(env, "_t", t0)
            oc = getattr(env, "_oc", None)
            if oc is not None and hasattr(oc, "detect_objects"):
                try:
                    oc.detect_objects()
                except Exception:
                    pass
            micro = micro_actions_for_branch_preview(cand, noop_action, fc_len)
            (
                accumulated_reward,
                terminated_rollout_any,
                truncated_rollout_any,
                last_term,
                last_trunc,
                steps_done,
                last_r,
            ) = _run_env_micro_rollout(env, micro)
            speculative_steps += steps_done
            _save_real_branch_preview_png(
                capture_env, cand, real_preview_frame_dir, real_preview_basename, prog
            )
            _fill_branch_row(
                cand,
                micro,
                steps_done,
                accumulated_reward,
                last_r,
                terminated_rollout_any,
                truncated_rollout_any,
                last_term,
                last_trunc,
            )
        except Exception as ex:
            prog.warning("real lookahead branch %s failed: %s", cand, ex)
            compact[cand] = {"rollout_error": str(ex)}
            full_table[cand] = {"rollout_error": str(ex)}

    try:
        ale_restore_modes(ale, mode, snap0)
        setattr(env, "_t", t0)
        oc = getattr(env, "_oc", None)
        if oc is not None and hasattr(oc, "detect_objects"):
            try:
                oc.detect_objects()
            except Exception:
                pass
    except Exception as ex:
        return compact, full_table, mode, f"恢复 ALE 快照失败（严重）: {ex}", speculative_steps

    return compact, full_table, mode, "", speculative_steps


def wm_brief_to_compact_branch_entry(
    brief: Dict[str, Any], *, lives_fallback: Any
) -> Dict[str, Any]:
    if not brief:
        return {"rollout_error": "wm_brief_empty"}
    err = brief.get("wm_prediction_error")
    if err:
        return {"rollout_error": str(err)}
    px, py = brief.get("player_x"), brief.get("player_y")
    if px is None and py is None:
        return {"rollout_error": "wm_no_player_coords"}
    out: Dict[str, Any] = {
        "player_xy": [
            int(px) if px is not None else None,
            int(py) if py is not None else None,
        ],
        "lives": lives_fallback,
        "has_key_guess_wm": bool(brief.get("has_key_guess")),
    }
    metrics = brief.get("metrics")
    if isinstance(metrics, dict) and metrics:
        out["metrics"] = dict(metrics)
    return out


def build_wm_one_step_branch_table(
    *,
    init_fn: Any,
    step_fn: Any,
    wm_ns: Dict[str, Any],
    actions: List[str],
    real_history: List[str],
    real_objects_snapshot: Optional[Dict[str, Any]],
    noop_action: str,
    fire_commit_chain_len: int,
    wm_lookahead_source: str,
    lives_from_compact: Dict[str, Any],
    prog: logging.Logger,
    wm_preview_frame_dir: Optional[str] = None,
    wm_preview_basename: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, int]:
    """
    在世界模型上对各候选动作做 hypothetical rollout（`chain_len>1`：每候选动作连续按住 K 帧；不修改真实 ALE）。
    返回 compact 的字典形态贴近 _compact_real_env_state，便于 v3 §3 / 启发式复用。
    """
    compact: Dict[str, Any] = {}
    full_table: Dict[str, Any] = {}
    speculative_steps = 0
    fc_len = max(1, int(fire_commit_chain_len))
    lives_fb = lives_from_compact.get("lives")
    snap_mode = f"wm_{wm_lookahead_source}"

    def _init_branch_state() -> Any:
        if wm_lookahead_source == "current_real_state":
            return rpe._build_wm_state_from_real_snapshot(
                init_fn, real_objects_snapshot, wm_ns
            )
        st = init_fn()
        for h in real_history:
            step_fn(st, h)
        return st

    for cand in actions:
        try:
            st = _init_branch_state()
            micro = micro_actions_for_branch_preview(cand, noop_action, fc_len)
            steps_done = 0
            for ma in micro:
                step_fn(st, ma)
                speculative_steps += 1
                steps_done += 1

            if wm_preview_frame_dir and (wm_preview_basename or "").strip():
                png_path = os.path.join(
                    wm_preview_frame_dir,
                    f"{wm_preview_basename.strip()}_pred_{rpe._safe_frame_token(cand)}.png",
                )
                save_exec_py_wm_state_to_png(wm_ns=wm_ns, state=st, path=png_path, prog=prog)

            brief = rpe._wm_brief_snapshot(wm_ns, st)
            c_ent = wm_brief_to_compact_branch_entry(brief, lives_fallback=lives_fb)
            compact[cand] = c_ent
            full_table[cand] = {
                "WM_compact_after": c_ent,
                "WM_full_elements_after": rpe._wm_full_elements(wm_ns, st),
                "micro_actions_simulated": list(micro[:steps_done]),
                "fire_commit_chain_len_requested": fc_len,
                "wm_lookahead_source": wm_lookahead_source,
                "wm_brief_raw": brief,
            }
        except Exception as ex:
            prog.warning("wm lookahead branch %s failed: %s", cand, ex)
            compact[cand] = {"rollout_error": str(ex)}
            full_table[cand] = {"rollout_error": str(ex)}

    return compact, full_table, snap_mode, "", speculative_steps


def build_llm_wm_one_step_branch_table(
    *,
    llm_wm: LLMWorldModel,
    current_state_dict: Dict[str, Any],
    actions: List[str],
    lives_fallback: Any,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    prog: logging.Logger,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, int]:
    """
    使用 LLM 作为 world model，一次调用预测所有候选动作的下一帧关键状态。
    返回 (compact_by_action, full_by_action, snapshot_mode, error_or_empty, llm_calls_count)，
    接口与 build_real_one_step_branch_table / build_wm_one_step_branch_table 一致。
    """
    compact: Dict[str, Any] = {}
    full_table: Dict[str, Any] = {}
    snap_mode = "llm_wm"

    try:
        all_results = llm_wm.predict_all_actions(
            current_state_dict,
            actions,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as ex:
        prog.warning("llm_wm predict_all_actions failed: %s", ex)
        err_entry = {"rollout_error": str(ex)}
        for cand in actions:
            compact[cand] = err_entry
            full_table[cand] = {"rollout_error": str(ex)}
        return compact, full_table, snap_mode, str(ex), 1

    for cand in actions:
        predicted = all_results.get(cand, {"llm_wm_error": "missing from response"})
        c_ent = compact_from_llm_wm_state(predicted)
        compact[cand] = c_ent
        full_table[cand] = {
            "LLM_WM_compact_after": c_ent,
            "LLM_WM_outcome": predicted,
            "llm_wm_model": model,
            "action_predicted": cand,
            "llm_wm_error": predicted.get("llm_wm_error"),
        }

    return compact, full_table, snap_mode, "", 1  # 1 次 LLM 调用
