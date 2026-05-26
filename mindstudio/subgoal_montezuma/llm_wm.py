"""
LLM as World Model — 用 LLM 在一次调用中预测所有候选动作的下一帧关键状态。

设计原则：
- 1 次 LLM 调用 = N 个候选动作的预测（而非 N 次独立调用）
- 输出只包含规划所需的精简状态：player 坐标、存活、得分/关键事件
- 内置缓存：同一 state_hash 不重复调用
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# System prompt — 一次预测所有候选动作
# ──────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are a compact Atari game physics simulator.
Given the current game state and a list of candidate actions, predict the outcome of each action in ONE step.

For each action, output ONLY the minimal state needed for planning:
- player_x, player_y: player position after the action
- alive: whether the player survives (false if hit by enemy/skull/bullet or falls off)
- item_collected: whether the player collects an item (key, amulet, torch, egg, fruit, etc.)
- enemy_killed: whether the player kills an enemy (by shooting or stomping)
- hit_by_enemy: whether the player is damaged/killed by an enemy, skull, or bullet

Return ONLY a JSON object mapping each action name to its outcome:
{
  "ACTION_NAME": {"player_x": int, "player_y": int, "alive": bool, "item_collected": bool, "enemy_killed": bool, "hit_by_enemy": bool},
  ...
}
No explanations. No markdown. Only JSON.
"""

_MAX_OBJECTS_IN_PROMPT = 20


def _state_hash(state_dict: Dict[str, Any], actions: Tuple[str, ...]) -> str:
    """为 (state, actions) 对生成缓存 key。"""
    objs = state_dict.get("objects", [])
    key_data = [
        {"type": o.get("type"), "x": o.get("x"), "y": o.get("y")}
        for o in objs
        if isinstance(o, dict)
    ]
    raw = json.dumps({"o": key_data, "a": sorted(actions)}, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()


def _build_user_prompt(state_dict: Dict[str, Any], actions: List[str]) -> str:
    """构造一次预测所有候选动作的 user prompt。"""
    objs = state_dict.get("objects", [])
    trimmed: List[Dict[str, Any]] = []
    for o in objs[:_MAX_OBJECTS_IN_PROMPT]:
        if not isinstance(o, dict):
            continue
        entry: Dict[str, Any] = {}
        for k in ("type", "x", "y", "w", "h"):
            if k in o:
                entry[k] = o[k]
        trimmed.append(entry)

    payload = {
        "game": state_dict.get("game", "unknown"),
        "lives": state_dict.get("lives"),
        "objects": trimmed,
        "candidate_actions": actions,
    }
    return json.dumps(payload, ensure_ascii=False)


def _strip_think(text: str) -> str:
    """剥离 <think>...</think> 思考块。"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _parse_multi_action_response(
    raw: str, actions: List[str]
) -> Dict[str, Dict[str, Any]]:
    """
    解析 LLM 返回的 JSON，得到 {action -> outcome_dict}。
    容错：剥离 think 块 / markdown，找第一个 {...}。
    """
    text = _strip_think(raw).strip()

    # 去掉 markdown 代码块
    if text.startswith("```"):
        lines = text.splitlines()
        inner, in_block = [], False
        for line in lines:
            if line.startswith("```"):
                in_block = not in_block
                continue
            inner.append(line)
        text = "\n".join(inner).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}

    if not isinstance(parsed, dict):
        return {}

    result: Dict[str, Dict[str, Any]] = {}
    for action in actions:
        outcome = parsed.get(action)
        if isinstance(outcome, dict):
            result[action] = outcome
    return result


def _outcome_to_state(
    outcome: Dict[str, Any],
    original_state: Dict[str, Any],
) -> Dict[str, Any]:
    """将精简 outcome 转为供 compact_from_llm_wm_state 使用的内部格式。"""
    px = outcome.get("player_x")
    py = outcome.get("player_y")
    alive = outcome.get("alive", True)
    item_collected = bool(outcome.get("item_collected", False))
    enemy_killed = bool(outcome.get("enemy_killed", False))
    hit_by_enemy = bool(outcome.get("hit_by_enemy", False))

    lives = original_state.get("lives")
    if not alive and lives is not None:
        try:
            lives = max(0, int(lives) - 1)
        except (TypeError, ValueError):
            pass

    objs: List[Dict[str, Any]] = []
    if px is not None and py is not None:
        objs.append({"type": "Player", "x": int(px), "y": int(py), "w": 8, "h": 20})

    return {
        "game": original_state.get("game"),
        "lives": lives,
        "num_objects": len(objs),
        "objects": objs,
        "alive": alive,
        "item_collected": item_collected,
        "enemy_killed": enemy_killed,
        "hit_by_enemy": hit_by_enemy,
    }


class LLMWorldModel:
    """
    用一次 LLM 调用同时预测所有候选动作的下一帧关键状态。

    主接口：
      predict_all_actions(state_dict, actions) -> {action: state_dict}
      predict_next_state(state_dict, action)   -> state_dict  (兼容旧接口)
    """

    def __init__(self) -> None:
        self._cache: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def predict_all_actions(
        self,
        state_dict: Dict[str, Any],
        actions: List[str],
        *,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_api_retries: int = 4,
    ) -> Dict[str, Dict[str, Any]]:
        """
        一次 LLM 调用预测所有候选动作的下一帧。
        返回 {action -> state_dict}，失败的动作返回 {"llm_wm_error": ...}。
        """
        cache_key = _state_hash(state_dict, tuple(sorted(actions)))
        if cache_key in self._cache:
            return self._cache[cache_key]

        user_prompt = _build_user_prompt(state_dict, actions)

        try:
            raw = _llm_call(
                system=_SYSTEM_PROMPT,
                user=user_prompt,
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                max_api_retries=max_api_retries,
            )
        except Exception as e:
            _log.warning("LLM WM call failed: %s", e)
            err_state = _make_error_state(str(e), state_dict)
            results = {a: err_state for a in actions}
            self._cache[cache_key] = results
            return results

        outcomes = _parse_multi_action_response(raw, actions)
        if not outcomes:
            _log.warning("LLM WM multi-action response unparseable: %r", raw[:200])

        results: Dict[str, Dict[str, Any]] = {}
        for action in actions:
            if action in outcomes:
                results[action] = _outcome_to_state(outcomes[action], state_dict)
            else:
                results[action] = _make_error_state(
                    f"action not in response (got keys: {list(outcomes.keys())[:6]})",
                    state_dict,
                )

        self._cache[cache_key] = results
        return results

    def predict_next_state(
        self,
        state_dict: Dict[str, Any],
        action: str,
        *,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_api_retries: int = 4,
    ) -> Dict[str, Any]:
        """兼容旧接口：单动作预测（内部复用 predict_all_actions）。"""
        all_res = self.predict_all_actions(
            state_dict,
            [action],
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_api_retries=max_api_retries,
        )
        return all_res.get(action, _make_error_state("predict_all_actions missing action", state_dict))

    def clear_cache(self) -> None:
        self._cache.clear()


def _make_error_state(msg: str, original_state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "llm_wm_error": msg,
        "objects": [],
        "lives": original_state.get("lives"),
        "game": original_state.get("game"),
        "num_objects": 0,
    }


def _llm_call(
    *,
    system: str,
    user: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    max_api_retries: int,
) -> str:
    """调用 OpenAI 兼容接口，带指数退避重试。"""
    from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120)
    transient = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
    last_err: Optional[BaseException] = None
    for attempt in range(max(1, max_api_retries)):
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except transient as e:
            last_err = e
            if attempt + 1 >= max_api_retries:
                raise
            delay = min(60.0, 2.0 * (2 ** attempt))
            delay += random.uniform(0.0, min(3.0, 0.2 * delay))
            _log.warning(
                "LLM WM transient error (%s/%s): %s; retry in %.1fs",
                attempt + 1, max_api_retries, e, delay,
            )
            time.sleep(delay)
    assert last_err is not None
    raise last_err


def compact_from_llm_wm_state(
    state_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """
    将 LLM WM 预测结果转为 compact 格式（对齐 _compact_real_env_state）：
    {"player_xy": [x, y] | null, "lives": int | null, ...}
    出错时返回 {"rollout_error": "..."}。
    """
    err = state_dict.get("llm_wm_error")
    if err:
        return {"rollout_error": str(err)}

    objs = state_dict.get("objects", [])
    player_xy = None
    for o in objs:
        if not isinstance(o, dict):
            continue
        if "PLAYER" in str(o.get("type", "")).upper():
            x, y = o.get("x"), o.get("y")
            if x is not None and y is not None:
                player_xy = [int(x), int(y)]
            break

    compact: Dict[str, Any] = {
        "player_xy": player_xy,
        "lives": state_dict.get("lives"),
        "num_objects": state_dict.get("num_objects", len(objs)),
    }
    # 透传事件标志（供 planner prompt 使用）
    for flag in ("alive", "item_collected", "enemy_killed", "hit_by_enemy"):
        if flag in state_dict:
            compact[flag] = state_dict[flag]
    return compact
