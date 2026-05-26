#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LLM-generated subgoal controllers executed against the real Montezuma env."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from scripts.run_wm_plan_execute_montezuma import (  # noqa: E402
    _compact_real_env_state,
    _format_prompt_template,
    _llm_chat_openai_compatible,
    _montezuma_action_semantics,
    _real_env_all_objects_snapshot,
    _save_frame_png,
    _save_llm_turn_prompt_files,
    _setup_progress_logger,
)


def _json_clone(obj: Any) -> Any:
    """深拷贝为可 json 序列化的纯数据（用于 prompt / 落盘）。"""
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


def _slim_state_for_prompt(st: Any) -> Any:
    if not isinstance(st, dict):
        return st
    return {
        "game": st.get("game"),
        "lives": st.get("lives"),
        "num_objects": st.get("num_objects"),
        "compact": st.get("compact"),
        "note": "full objects list omitted in last_failure; see current_state / history",
    }


def _failure_for_prompt(fb: Dict[str, Any]) -> Dict[str, Any]:
    """把执行失败反馈压薄后喂给 LLM，避免 state 整表重复占 token。"""
    if not fb:
        return {}
    out = dict(fb)
    if "state" in out:
        out["state"] = _slim_state_for_prompt(out.get("state"))
    return out


def _format_player_trace_from_history_rows(rows: List[Dict[str, Any]]) -> str:
    """与 mindstu_plan_result.json 中 history 行一致：START=本段第一步前坐标，其后为 action 与 state_after 的 player_xy。"""
    if not rows:
        return "(本段无 env 步记录)"
    parts: List[str] = []
    first = rows[0]
    before = (first.get("state_before_compact") or {}).get("player_xy")
    if isinstance(before, list) and len(before) >= 2:
        try:
            parts.append(f"START [{int(before[0])},{int(before[1])}]")
        except Exception:
            parts.append(f"START {before}")
    for row in rows:
        act = row.get("action") or "?"
        after = (row.get("state_after_compact") or {}).get("player_xy")
        if isinstance(after, list) and len(after) >= 2:
            try:
                parts.append(f"{act} [{int(after[0])},{int(after[1])}]")
            except Exception:
                parts.append(f"{act} {after}")
        else:
            parts.append(str(act))
    return " | ".join(parts)


def _format_recent_failures_prompt_block(fail_memory: deque) -> str:
    """最近至多 3 次失败的 Python + 该次执行轨迹（与 result.json 的 history 同源）。"""
    if not fail_memory:
        return "(当前 subgoal 尚无失败重试；若是首次规划则此处为空。)"
    lines: List[str] = []
    for i, rec in enumerate(fail_memory, start=1):
        att = rec.get("attempt")
        reason = rec.get("reason")
        lines.append(f"### 本 subgoal 第 {i} 条失败记录（对应 plan 的 attempt 索引={att}, reason={reason}）")
        err = rec.get("error")
        if err:
            lines.append(f"codegen/load 错误摘要: {err}")
        code = (rec.get("code") or "").strip()
        if code:
            lines.append("```python\n" + code + "\n```")
        else:
            lines.append("```python\n# (无可用代码)\n```")
        lines.append("该次执行真实轨迹（START=第一步执行前 player_xy；之后为 action 与执行后 player_xy，与 mindstu_plan_result.json 的 history 字段一致）：")
        lines.append(rec.get("trace") or "(无轨迹)")
        lines.append("")
    return "\n".join(lines).strip()


def _extract_python_code(text: str) -> str:
    s = text.strip()
    m = re.search(r"```(?:python|py)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return s + ("\n" if not s.endswith("\n") else "")


def _load_subgoal_module(path: str) -> ModuleType:
    name = f"mindstu_subgoal_{abs(hash(os.path.abspath(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    for fn_name in ("plan", "is_done"):
        if not callable(getattr(mod, fn_name, None)):
            raise RuntimeError(f"{path} must define callable {fn_name}()")
    if not isinstance(getattr(mod, "SUBGOAL_NAME", ""), str):
        raise RuntimeError(f"{path} must define SUBGOAL_NAME: str")
    return mod


def _state_for_code(env: Any) -> Dict[str, Any]:
    state = _real_env_all_objects_snapshot(env)
    state["compact"] = _compact_real_env_state(env)
    return state


def _lives_from_compact_state(state: Dict[str, Any]) -> Optional[int]:
    c = state.get("compact")
    if not isinstance(c, dict):
        return None
    v = c.get("lives")
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _player_obj(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        typ = str(obj.get("type") or obj.get("category") or "").lower()
        if "player" in typ:
            return obj
    return None


def _find_obj(state: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    needle = name.lower()
    for obj in state.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        typ = str(obj.get("type") or obj.get("category") or "").lower()
        if needle in typ:
            return obj
    return None


def _player_y_from_compact(row: Any, key: str) -> Optional[int]:
    if not isinstance(row, dict):
        return None
    compact = row.get(key)
    if not isinstance(compact, dict):
        return None
    xy = compact.get("player_xy")
    if not (isinstance(xy, list) and len(xy) >= 2):
        return None
    try:
        return int(xy[1])
    except Exception:
        return None


def _recent_down_no_longer_descends(history: List[Dict[str, Any]], *, consecutive: int = 2) -> bool:
    stable = 0
    for row in reversed(history[-12:]):
        if not isinstance(row, dict) or row.get("action") != "DOWN":
            if stable:
                break
            continue
        before_y = _player_y_from_compact(row, "state_before_compact")
        after_y = _player_y_from_compact(row, "state_after_compact")
        if before_y is None or after_y is None:
            break
        if after_y <= before_y:
            stable += 1
            if stable >= consecutive:
                return True
        else:
            break
    return False


def _recent_actions_no_player_move(history: List[Dict[str, Any]], actions: Tuple[str, ...], *, consecutive: int = 4) -> bool:
    stable = 0
    for row in reversed(history[-16:]):
        if not isinstance(row, dict) or row.get("action") not in actions:
            if stable:
                break
            continue
        before = (row.get("state_before_compact") or {}).get("player_xy") or []
        after = (row.get("state_after_compact") or {}).get("player_xy") or []
        if len(before) < 2 or len(after) < 2:
            break
        try:
            if int(before[0]) == int(after[0]) and int(before[1]) == int(after[1]):
                stable += 1
                if stable >= consecutive:
                    return True
            else:
                break
        except Exception:
            break
    return False


def _last_player_xy(history: List[Dict[str, Any]]) -> Optional[List[int]]:
    for row in reversed(history):
        compact = row.get("state_after_compact") if isinstance(row, dict) else None
        if not isinstance(compact, dict):
            continue
        xy = compact.get("player_xy")
        if isinstance(xy, list) and len(xy) >= 2:
            try:
                return [int(xy[0]), int(xy[1])]
            except Exception:
                return None
    return None


def _builtin_subgoal_done(subgoal_index: int, state: Dict[str, Any], history: List[Dict[str, Any]]) -> Optional[bool]:
    """Known hard checks for early subgoals; prevents generated is_done() from advancing too early."""
    p = _player_obj(state)
    if not p:
        return None
    try:
        x = int(p.get("x", 0))
        y = int(p.get("y", 0))
    except Exception:
        return None
    if subgoal_index == 1:
        # Prefer a closed-loop condition over a hard y threshold: keep pressing
        # DOWN until REAL player.y stops increasing for consecutive DOWN steps.
        return 60 <= x <= 96 and _recent_down_no_longer_descends(history, consecutive=2)
    if subgoal_index == 2:
        # Do not allow the conveyor/right-walk subgoal to finish while still on the
        # central ladder height.
        return x >= 90
    if subgoal_index == 3:
        rope = _find_obj(state, "rope")
        rope_x = int(rope.get("x", 112)) if rope else 112
        # Reaching the rope is a separate goal. Accept when the player is close to
        # the rope after the right jump, but before we require a landing on the right platform.
        return abs((x + 4) - rope_x) <= 12 and 96 <= y <= 112
    if subgoal_index == 4:
        # 不在这里用窄 x/y 窗拦截：合法落点可达 x≈140+、y 与解析尺度有关；交给
        # subgoal_4.py 的 is_done（prompt：Platform bbox + 静止）判断。返回 None=不否决。
        return None
    return None


def _accept_is_done(subgoal_index: int, state: Dict[str, Any], history: List[Dict[str, Any]], prog: Any) -> bool:
    builtin = _builtin_subgoal_done(subgoal_index, state, history)
    if builtin is False:
        prog.warning(
            "generated is_done() returned true but builtin subgoal_%s verifier rejected state=%s",
            subgoal_index,
            state.get("compact"),
        )
        return False
    return True


def _forced_action_when_not_done(subgoal_index: int, allowed_actions: List[str]) -> Optional[str]:
    if subgoal_index == 1 and "DOWN" in allowed_actions:
        return "DOWN"
    if subgoal_index == 3 and "RIGHTFIRE" in allowed_actions:
        return "RIGHTFIRE"
    if subgoal_index == 4 and "UP" in allowed_actions:
        return "UP"
    if subgoal_index == 5 and "RIGHT" in allowed_actions:
        return "RIGHT"
    if subgoal_index in (2, 4) and "RIGHT" in allowed_actions:
        return "RIGHT"
    return None


def _override_action_for_subgoal(
    subgoal_index: int,
    action: str,
    allowed_actions: List[str],
    history: List[Dict[str, Any]],
) -> Tuple[str, Optional[str]]:
    if subgoal_index == 4:
        if action == "DOWN" and "UP" in allowed_actions:
            return "UP", "subgoal4_no_down_on_rope"
        last_xy = _last_player_xy(history)
        last_y = last_xy[1] if last_xy else None
        if action == "RIGHT" and last_y is not None and last_y <= 98 and "RIGHTFIRE" in allowed_actions:
            return "RIGHTFIRE", "subgoal4_jump_right_from_rope_after_climbing"
        if action in ("RIGHT", "RIGHTFIRE") and "UP" in allowed_actions:
            if _recent_actions_no_player_move(history, ("RIGHT", "RIGHTFIRE"), consecutive=4):
                if last_y is None or last_y >= 99:
                    return "UP", "subgoal4_climb_before_right_jump"
                if action == "RIGHT" and "RIGHTFIRE" in allowed_actions:
                    return "RIGHTFIRE", "subgoal4_right_needs_fire_after_climbing"
    if subgoal_index == 5:
        last_xy = _last_player_xy(history)
        if last_xy:
            x, y = last_xy
            if action == "DOWN" and y < 100 and x < 132 and "RIGHT" in allowed_actions:
                return "RIGHT", "subgoal5_reach_right_ladder_before_down"
    return action, None


def _validate_actions(raw: Any, allowed_actions: List[str], *, max_len: int) -> List[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    allowed = set(allowed_actions)
    for a in raw[:max_len]:
        a_str = str(a)
        if a_str in allowed:
            out.append(a_str)
    return out


def _trim_jsonable(obj: Any, *, max_chars: int) -> Any:
    text = json.dumps(obj, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return obj
    return {"truncated": True, "preview": text[-max_chars:]}


def _build_prompt(
    *,
    template: str,
    subgoal_index: int,
    max_subgoals: int,
    plan_chunk_steps: int,
    allowed_actions: List[str],
    state: Dict[str, Any],
    initial_env_state: Dict[str, Any],
    history: List[Dict[str, Any]],
    previous_code: str,
    last_failure: Dict[str, Any],
    recent_failures_raw: str,
) -> str:
    payload = {
        "subgoal_index": subgoal_index,
        "max_subgoals": max_subgoals,
        "plan_chunk_steps": plan_chunk_steps,
        "allowed_actions": allowed_actions,
        "action_semantics": _montezuma_action_semantics(),
        "initial_state": initial_env_state,
        "current_state": state,
        "full_history": _trim_jsonable(history, max_chars=24000),
        "previous_code_raw": previous_code[-12000:],
        "last_failure": _failure_for_prompt(last_failure),
        "recent_failures_raw": recent_failures_raw,
    }
    return _format_prompt_template(template, payload)


def _call_llm_for_subgoal(
    *,
    args: argparse.Namespace,
    template: str,
    subgoal_index: int,
    attempt: int,
    allowed_actions: List[str],
    env: Any,
    initial_env_state: Dict[str, Any],
    history: List[Dict[str, Any]],
    previous_code: str,
    last_failure: Dict[str, Any],
    recent_failures_raw: str,
    prompt_dir: Optional[str],
    frames_dir: Optional[str],
    prog: Any,
) -> Tuple[str, str, str]:
    state = _state_for_code(env)
    user = _build_prompt(
        template=template,
        subgoal_index=subgoal_index,
        max_subgoals=args.max_subgoals,
        plan_chunk_steps=args.plan_chunk_steps,
        allowed_actions=allowed_actions,
        state=state,
        initial_env_state=initial_env_state,
        history=history,
        previous_code=previous_code,
        last_failure=last_failure,
        recent_failures_raw=recent_failures_raw,
    )
    system = (
        "You generate small Python controllers for the real Atari Montezuma's Revenge env. "
        "Return only executable Python code."
    )

    image_path: Optional[str] = None
    if args.llm_include_current_frame_image and frames_dir:
        image_path = os.path.join(frames_dir, f"before_subgoal_{subgoal_index:02d}_attempt_{attempt:02d}.png")
        if not _save_frame_png(env, image_path, prog):
            image_path = None

    if prompt_dir:
        _save_llm_turn_prompt_files(
            prompt_dir,
            planner_loop_index=subgoal_index * 100 + attempt,
            system=system,
            user_message=user,
            context_payload={
                "subgoal_index": subgoal_index,
                "attempt": attempt,
                "allowed_actions": allowed_actions,
                "initial_env_get_state": initial_env_state,
                "state": state,
                "history_tail": history[-20:],
                "last_failure": last_failure,
                "recent_failures_raw": recent_failures_raw,
            },
            context_before_budget={
                "history": history,
                "previous_code_chars": len(previous_code),
            },
            model=args.llm_model,
            temperature=args.llm_temperature,
            current_frame_image_path=image_path,
        )

    api_key = os.environ.get(args.llm_api_key_env, "")
    if not api_key:
        raise RuntimeError(f"missing API key env: {args.llm_api_key_env}")
    try:
        raw = _llm_chat_openai_compatible(
            system=system,
            user=user,
            model=args.llm_model,
            temperature=args.llm_temperature,
            max_tokens=args.llm_max_tokens,
            base_url=args.llm_base_url,
            api_key=api_key,
            image_path=image_path,
        )
    except Exception as e:
        if image_path and "does not accept image input" in str(e):
            prog.warning("model does not accept image input; retrying subgoal generation without image")
            raw = _llm_chat_openai_compatible(
                system=system,
                user=user,
                model=args.llm_model,
                temperature=args.llm_temperature,
                max_tokens=args.llm_max_tokens,
                base_url=args.llm_base_url,
                api_key=api_key,
                image_path=None,
            )
        else:
            raise
    return raw, _extract_python_code(raw), user


def _call_llm_self_heal_subgoal(
    *,
    args: argparse.Namespace,
    subgoal_index: int,
    attempt: int,
    out_dir: str,
    code_path: str,
    last_failure: Dict[str, Any],
    recent_failures_raw: str,
    template_path: str,
    env: Any,
    history: List[Dict[str, Any]],
    previous_code: str,
    prog: Any,
) -> Tuple[str, str, str]:
    """真机失败后的重试：用带文件工具的 Agent 读 progress.log / 改 subgoal_k.py。"""
    hca = os.path.join(_repo_root, "mindstudio_claude_as_a_method")
    if hca not in sys.path:
        sys.path.insert(0, hca)
    from agent_loop import chat_with_tools_loop
    from tool_executor import ToolExecutor, openai_tool_schemas

    api_key = os.environ.get(args.llm_api_key_env, "")
    if not api_key:
        raise RuntimeError(f"missing API key env: {args.llm_api_key_env}")
    from openai import OpenAI

    executor = ToolExecutor(repo_root=Path(_repo_root), work_dir=Path(out_dir))
    st = _state_for_code(env)
    client = OpenAI(api_key=api_key, base_url=args.llm_base_url, timeout=600.0)
    log_path = os.path.join(out_dir, "progress.log")

    system = (
        "你是 Montezuma 真机子目标 Python 控制器的自愈工程师。**必须**用工具读取证据再修改代码。\n"
        "步骤：1) read_file / grep_in_file 阅读 progress.log 中的 WARNING、lives_lost、replan 等；"
        "2) read_file 阅读当前子目标 .py；"
        "3) 可选 read_file 阅读规划模板中对本子目标的说明；"
        "4) write_file 写回完整可执行 Python（SUBGOAL_NAME、is_done、plan）。\n"
        "禁止臆造日志；改完后用简短中文说明根因与修改。"
    )
    user = (
        f"修正子目标 {subgoal_index}（第 {attempt} 次重试，上一轮真机已失败）。\n\n"
        f"工具请使用下列**绝对路径**：\n"
        f"- progress.log: {log_path}\n"
        f"- 子目标代码（必须写回）: {code_path}\n"
        f"- 规划模板（只读）: {template_path}\n\n"
        f"last_failure:\n{json.dumps(_failure_for_prompt(last_failure), ensure_ascii=False, indent=2)}\n\n"
        f"recent_failures_raw:\n{recent_failures_raw}\n\n"
        f"当前 env compact:\n{json.dumps(st.get('compact'), ensure_ascii=False, default=str)}\n"
        f"history 行数: {len(history)}\n\n"
        f"此前已冻结子目标代码摘要（末尾 6000 字符）:\n{previous_code[-6000:]}\n"
    )

    agent_turns = max(1, int(getattr(args, "agent_max_turns", 20)))
    heal_tokens = max(8192, int(args.llm_max_tokens))
    final = chat_with_tools_loop(
        client=client,
        model=args.llm_model,
        temperature=min(0.25, float(args.llm_temperature)),
        max_tokens=heal_tokens,
        system=system,
        user=user,
        tool_schemas=openai_tool_schemas(),
        dispatch=executor.dispatch,
        max_turns=agent_turns,
        prog=prog,
    )
    code = ""
    try:
        with open(code_path, "r", encoding="utf-8") as f:
            code = f.read()
    except OSError:
        code = ""
    code = (code or "").strip()
    if not code:
        code = _extract_python_code(final).strip()
    if not code:
        raise RuntimeError("self-heal agent 未产生可用的 subgoal 代码（请检查模型是否支持 tools、是否调用了 write_file）")
    return final, code + "\n", user


def _execute_subgoal(
    *,
    mod: ModuleType,
    env: Any,
    subgoal_index: int,
    allowed_actions: List[str],
    history: List[Dict[str, Any]],
    max_steps: int,
    plan_chunk_steps: int,
    frames_dir: Optional[str],
    enable_runner_subgoal_guards: bool,
    prog: Any,
) -> Tuple[bool, Dict[str, Any]]:
    subgoal_name = str(getattr(mod, "SUBGOAL_NAME", f"subgoal_{subgoal_index}"))
    total_reward = 0.0
    executed = 0

    for local_step in range(max_steps):
        state_before = _state_for_code(env)
        try:
            done_by_code = bool(mod.is_done(state_before, history))
            done_accepted = (
                _accept_is_done(subgoal_index, state_before, history, prog)
                if enable_runner_subgoal_guards
                else True
            )
            if done_by_code and done_accepted:
                return True, {"reason": "is_done_before_step", "subgoal": subgoal_name, "steps": executed}
        except Exception as e:
            return False, {"reason": "is_done_error", "error": str(e), "subgoal": subgoal_name}

        try:
            planned = _validate_actions(
                mod.plan(state_before, history, allowed_actions),
                allowed_actions,
                max_len=max(1, plan_chunk_steps),
            )
        except Exception as e:
            return False, {"reason": "plan_error", "error": str(e), "subgoal": subgoal_name}
        if not planned:
            forced = None
            if enable_runner_subgoal_guards:
                builtin = _builtin_subgoal_done(subgoal_index, state_before, history)
                forced = _forced_action_when_not_done(subgoal_index, allowed_actions) if builtin is False else None
            if forced:
                prog.warning(
                    "generated plan() returned empty before verified subgoal_%s completion; forcing %s",
                    subgoal_index,
                    forced,
                )
                planned = [forced]
            else:
                return False, {"reason": "empty_or_invalid_plan", "subgoal": subgoal_name, "state": state_before}

        for action in planned:
            original_action = action
            override_reason = None
            if enable_runner_subgoal_guards:
                action, override_reason = _override_action_for_subgoal(subgoal_index, action, allowed_actions, history)
            if override_reason:
                prog.warning(
                    "subgoal=%s overriding action %s -> %s reason=%s",
                    subgoal_index,
                    original_action,
                    action,
                    override_reason,
                )
            state_before = _state_for_code(env)
            obs, reward, terminated, truncated, info = env.step(action)
            _ = obs
            executed += 1
            total_reward += float(reward)
            state_after = _state_for_code(env)
            row = {
                "subgoal_index": subgoal_index,
                "subgoal": subgoal_name,
                "local_step": local_step,
                "global_step": len(history),
                "action": action,
                "original_action": original_action if original_action != action else None,
                "override_reason": override_reason,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "state_before_compact": state_before.get("compact"),
                "state_after_compact": state_after.get("compact"),
                "info_preview": str(info)[:500],
            }
            history.append(row)
            prog.info(
                "subgoal=%s step=%s action=%s reward=%s terminated=%s truncated=%s after=%s",
                subgoal_index,
                executed,
                action,
                reward,
                terminated,
                truncated,
                state_after.get("compact"),
            )
            if frames_dir:
                _save_frame_png(env, os.path.join(frames_dir, f"after_step_{len(history):04d}_{action}.png"), prog)
            if terminated or truncated:
                return False, {
                    "reason": "env_done",
                    "subgoal": subgoal_name,
                    "steps": executed,
                    "total_reward": total_reward,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            lives_before = _lives_from_compact_state(state_before)
            lives_after = _lives_from_compact_state(state_after)
            if (
                lives_before is not None
                and lives_after is not None
                and lives_after < lives_before
            ):
                prog.warning(
                    "subgoal=%s lost a life (%s -> %s) after action=%s; aborting this attempt (triggers replay on replan)",
                    subgoal_name,
                    lives_before,
                    lives_after,
                    action,
                )
                return False, {
                    "reason": "lives_lost",
                    "subgoal": subgoal_name,
                    "steps": executed,
                    "total_reward": total_reward,
                    "lives_before": lives_before,
                    "lives_after": lives_after,
                    "last_action": action,
                }
            try:
                done_by_code = bool(mod.is_done(state_after, history))
                done_accepted = (
                    _accept_is_done(subgoal_index, state_after, history, prog)
                    if enable_runner_subgoal_guards
                    else True
                )
                if done_by_code and done_accepted:
                    return True, {
                        "reason": "is_done_after_step",
                        "subgoal": subgoal_name,
                        "steps": executed,
                        "total_reward": total_reward,
                    }
            except Exception as e:
                return False, {"reason": "is_done_error_after_step", "error": str(e), "subgoal": subgoal_name}

    return False, {
        "reason": "max_steps_exhausted",
        "subgoal": subgoal_name,
        "steps": executed,
        "total_reward": total_reward,
        "state": _state_for_code(env),
    }


def _history_len_through_subgoal(history: List[Dict[str, Any]], completed_subgoal_index: int) -> int:
    """保留 history 的前缀长度：包含「上一子目标」的最后一行（该步已在真机执行过）。

    对当前要跑的 subgoal K，应传 completed_subgoal_index=K-1，这样 trunc+replay 后环境处于
    subgoal K-1 最后一步 action 之后（例如 subgoal 3 失败则回到 subgoal 2 最后一步完成之后）。
    """
    if completed_subgoal_index < 1:
        return 0
    last = -1
    for i, row in enumerate(history):
        if row.get("subgoal_index") == completed_subgoal_index:
            last = i
    if last < 0:
        return len(history)
    return last + 1


def _reset_env_and_replay_history(
    env: Any,
    history: List[Dict[str, Any]],
    *,
    level_id: str,
    seed: int,
    prog: Any,
) -> None:
    """reset 后按 history 中每条记录的 action 顺序重放，使环境与截断后的 history 一致。"""
    env.reset(level_id=level_id, seed=seed)
    for idx, row in enumerate(history):
        action = row.get("action")
        if not action:
            continue
        _obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            prog.warning(
                "history replay stopped at index %s: terminated=%s truncated=%s",
                idx,
                terminated,
                truncated,
            )
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM 逐 subgoal 生成 Python 控制器并在真实 Montezuma env 执行")
    parser.add_argument("--game", type=str, default="montezumarevenge")
    parser.add_argument("--level", type=str, default="default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--prompt-template-path",
        type=str,
        default="mindstudio/prompts/montezuma_llm_mindstu_plan_v1.txt",
    )
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--max-subgoals", type=int, default=8)
    parser.add_argument("--max-steps-per-subgoal", type=int, default=80)
    parser.add_argument(
        "--max-plan-attempts-per-subgoal",
        type=int,
        default=10,
        help="每个 subgoal 最多调用 LLM 生成/修正代码的次数；上一次真实执行失败时会把 feedback 写入 last_failure 再传入 prompt",
    )
    parser.add_argument("--plan-chunk-steps", type=int, default=4)
    #Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen3-Next-80B-A3B-Instruct")
    parser.add_argument("--llm-temperature", type=float, default=0.2)
    parser.add_argument("--llm-max-tokens", type=int, default=4092)
    parser.add_argument("--llm-base-url", type=str, default="https://api.deepinfra.com/v1/openai")
    parser.add_argument("--llm-api-key-env", type=str, default="DEEPINFRA_API_KEY")
    parser.add_argument("--llm-include-current-frame-image", action="store_true")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--save-llm-prompts", action="store_true")
    parser.add_argument(
        "--enable-runner-subgoal-guards",
        action="store_true",
        help="启用 runner 内置的 Montezuma 专用 subgoal 完成/动作覆盖保护；默认关闭，策略应由生成的 subgoal_code 承担",
    )
    parser.add_argument(
        "--self-heal-replan",
        action="store_true",
        help="子目标重试（attempt>0）时用带文件工具的 Agent 读 progress.log 并写回 subgoal_k.py，"
        "代替仅依赖模板 + last_failure 的续写；首次生成仍用完整模板。",
    )
    parser.add_argument(
        "--agent-max-turns",
        type=int,
        default=20,
        help="自愈 Agent 每轮子目标最多 tool 对话轮数（仅当 --self-heal-replan）",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from games.registry import make

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.abspath(args.out_dir or os.path.join("planning_exec_logs", f"mindstu_plan_{ts}"))
    os.makedirs(out_dir, exist_ok=True)
    subgoal_dir = os.path.join(out_dir, "subgoal_code")
    os.makedirs(subgoal_dir, exist_ok=True)
    prompt_dir = os.path.join(out_dir, "llm_prompts") if args.save_llm_prompts else None
    if prompt_dir:
        os.makedirs(prompt_dir, exist_ok=True)
    frames_dir = os.path.join(out_dir, "frames") if args.save_frames or args.llm_include_current_frame_image else None
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)

    progress_log = os.path.join(out_dir, "progress.log")
    prog = _setup_progress_logger(progress_log)

    template_path = os.path.abspath(args.prompt_template_path)
    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()

    env_render_mode = "rgb_array" if frames_dir else "none"
    env = make(args.game, render_mode=env_render_mode)  # type: ignore[arg-type]
    history: List[Dict[str, Any]] = []
    subgoal_results: List[Dict[str, Any]] = []

    try:
        env.reset(level_id=args.level, seed=args.seed)
        gs = getattr(env, "get_state", None)
        raw_initial = gs() if callable(gs) else {}
        initial_env_state = _json_clone(raw_initial) if isinstance(raw_initial, dict) else {"note": "no dict from get_state", "repr": str(raw_initial)[:8000]}

        env_actions = list(env.action_space())
        preferred = ["NOOP", "UP", "DOWN", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE"]
        allowed_actions = [a for a in preferred if a in env_actions]
        if not allowed_actions:
            print("[error] empty allowed action set", file=sys.stderr)
            return 2

        previous_code = ""
        for subgoal_index in range(1, max(1, args.max_subgoals) + 1):
            if not args.quiet:
                print(f"[mindstu] planning subgoal_{subgoal_index}", file=sys.stderr, flush=True)
            done = False
            last_failure = {}
            fail_memory: deque = deque(maxlen=3)
            code_path = os.path.join(subgoal_dir, f"subgoal_{subgoal_index}.py")
            raw_path = os.path.join(subgoal_dir, f"subgoal_{subgoal_index}_raw.txt")

            n_plan_attempts = max(1, min(50, int(args.max_plan_attempts_per_subgoal)))
            for attempt in range(n_plan_attempts):
                recent_failures_raw = _format_recent_failures_prompt_block(fail_memory)
                if attempt > 0 and last_failure:
                    prog.info(
                        "subgoal_%s replan attempt %s/%s (last_failure reason=%s)",
                        subgoal_index,
                        attempt + 1,
                        n_plan_attempts,
                        last_failure.get("reason"),
                    )
                code = ""
                raw = ""
                use_self_heal = (
                    bool(getattr(args, "self_heal_replan", False))
                    and attempt > 0
                    and last_failure.get("reason") != "code_generation_or_load_failed"
                )
                try:
                    if use_self_heal:
                        prog.info(
                            "subgoal_%s attempt %s: using self-heal agent (tools) instead of template-only replan",
                            subgoal_index,
                            attempt,
                        )
                        raw, code, _user = _call_llm_self_heal_subgoal(
                            args=args,
                            subgoal_index=subgoal_index,
                            attempt=attempt,
                            out_dir=out_dir,
                            code_path=code_path,
                            last_failure=last_failure,
                            recent_failures_raw=recent_failures_raw,
                            template_path=template_path,
                            env=env,
                            history=history,
                            previous_code=previous_code,
                            prog=prog,
                        )
                    else:
                        raw, code, _user = _call_llm_for_subgoal(
                            args=args,
                            template=template,
                            subgoal_index=subgoal_index,
                            attempt=attempt,
                            allowed_actions=allowed_actions,
                            env=env,
                            initial_env_state=initial_env_state,
                            history=history,
                            previous_code=previous_code,
                            last_failure=last_failure,
                            recent_failures_raw=recent_failures_raw,
                            prompt_dir=prompt_dir,
                            frames_dir=frames_dir,
                            prog=prog,
                        )
                    with open(raw_path, "w", encoding="utf-8") as f:
                        f.write(raw)
                    with open(code_path, "w", encoding="utf-8") as f:
                        f.write(code)
                    mod = _load_subgoal_module(code_path)
                except Exception as e:
                    last_failure = {"reason": "code_generation_or_load_failed", "error": str(e), "attempt": attempt}
                    fail_memory.append(
                        {
                            "attempt": attempt,
                            "reason": "code_generation_or_load_failed",
                            "error": str(e),
                            "code": code or "(生成或写入前即失败，无代码)",
                            "trace": "(未在环境中执行：代码生成或加载失败)",
                        }
                    )
                    prog.exception("subgoal_%s attempt=%s code/load failed", subgoal_index, attempt)
                    continue

                hist_len_before = _history_len_through_subgoal(history, subgoal_index - 1)
                if hist_len_before != len(history):
                    prog.warning(
                        "subgoal_%s: history len %s != checkpoint %s (expected prefix through subgoal_%s only); using checkpoint",
                        subgoal_index,
                        len(history),
                        hist_len_before,
                        subgoal_index - 1,
                    )
                    del history[hist_len_before:]
                done, feedback = _execute_subgoal(
                    mod=mod,
                    env=env,
                    subgoal_index=subgoal_index,
                    allowed_actions=allowed_actions,
                    history=history,
                    max_steps=max(1, args.max_steps_per_subgoal),
                    plan_chunk_steps=max(1, args.plan_chunk_steps),
                    frames_dir=frames_dir,
                    enable_runner_subgoal_guards=bool(args.enable_runner_subgoal_guards),
                    prog=prog,
                )
                feedback["attempt"] = attempt
                last_failure = feedback
                if not done:
                    attempt_rows = history[hist_len_before:]
                    trace = _format_player_trace_from_history_rows(attempt_rows)
                    fail_memory.append(
                        {
                            "attempt": attempt,
                            "reason": feedback.get("reason"),
                            "code": code,
                            "trace": trace,
                        }
                    )
                    if attempt + 1 < n_plan_attempts:
                        n_drop = len(history) - hist_len_before
                        ck = history[hist_len_before - 1] if hist_len_before > 0 else None
                        prog.info(
                            "subgoal_%s replan: truncating %s failed rollout row(s), reset+replay %s history row(s) "
                            "(checkpoint after subgoal_%s last action=%s local_step=%s)",
                            subgoal_index,
                            n_drop,
                            hist_len_before,
                            subgoal_index - 1,
                            ck.get("action") if isinstance(ck, dict) else None,
                            ck.get("local_step") if isinstance(ck, dict) else None,
                        )
                        del history[hist_len_before:]
                        _reset_env_and_replay_history(
                            env,
                            history,
                            level_id=args.level,
                            seed=args.seed,
                            prog=prog,
                        )
                if done:
                    previous_code += f"\n\n# ===== subgoal_{subgoal_index}.py =====\n{code}"
                    subgoal_results.append({"subgoal_index": subgoal_index, "done": True, "feedback": feedback})
                    break

            if not done:
                subgoal_results.append({"subgoal_index": subgoal_index, "done": False, "feedback": last_failure})
                break

        result = {
            "ok": all(r.get("done") for r in subgoal_results) and len(subgoal_results) == args.max_subgoals,
            "out_dir": out_dir,
            "prompt_template_path": template_path,
            "allowed_actions": allowed_actions,
            "initial_env_get_state": initial_env_state,
            "subgoal_results": subgoal_results,
            "history": history,
            "final_state": _state_for_code(env),
        }
        with open(os.path.join(out_dir, "mindstu_plan_result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        if not args.quiet:
            print(f"[mindstu] wrote {out_dir}", file=sys.stderr, flush=True)
        return 0 if result["ok"] else 1
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
