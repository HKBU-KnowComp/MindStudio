#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
通用 session 采集器（适配 games/* 统一接口 GameEnv）。

**Session 含义**：
- 一个 session = 一个完整的游戏回合（episode）
- 从 reset() 开始，到 done（win/death/truncated）结束
- `--num-sessions 20` 表示收集 20 个完整的游戏回合

**动作策略**：
- `--action-policy random`（默认）：从 `games/<game>/prompt_settings_en.txt` 的 `[patch_actions]` 均匀随机（与 WM/planner 一致）；若无 patch 则回退 `env.action_space()`
- `--action-policy custom --policy-file <file>`：使用自定义策略文件
  - 策略文件必须定义 `select_action(state, action_space)` 函数
  - 示例：`scripts/example_policy.py`
- `--action-policy predefined --sequence-file <file> --sequence-name <name>`：使用预定义的动作序列
  - 动作序列文件是 Python 文件，包含动作列表变量（如 `montezuma_actions_basic`）
  - 使用 `--sequence-name` 指定要使用的变量名
  - 示例：`--action-policy predefined --sequence-file games/montezumarevenge/actions_lists/actions_list_montezuma.py --sequence-name montezuma_actions_basic`

输出目录约定：
games/<game>/datasets/<policy>_sessions/<level_id>/
  - session_YYYYmmdd_HHMMSS_000/          # session 文件夹
    - session_YYYYmmdd_HHMMSS_000.json    # session 数据
    - frames/                              # 图像文件夹
      - frame_00000.png                   # 首帧
      - frame_00001.png                   # 中间帧
      - frame_XXXXX.png                   # 末帧
  - last_session.json                     # 最后一个 session 的副本（向后兼容）

目录命名规则：
- action-policy=random -> datasets/random_sessions/
- action-policy=llm -> datasets/llm_sessions/
- action-policy=custom -> datasets/custom_sessions/
- action-policy=predefined -> datasets/predefined_sessions/
- action-policy=llm_planner -> datasets/llm_planner_sessions/（默认先「一次 reset + 与 predefined 相同的 probe 动作列表」连续执行，整段 transition 写入 meta 再规划；--no-llm-planner-probe 可关；建议 --save-images）
- 如果没有指定 level，使用 level0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _set_poeworld_seed(seed: int) -> None:
    """对齐 poe-world make_observations.set_seed：只 seed Python/numpy，不传 ALE reset(seed=)。"""
    import numpy as np

    np.random.seed(int(seed))
    random.seed(int(seed))


def _reset_env_poeworld(env: Any, *, level_id: Optional[str], seed: int) -> Tuple[Any, Any]:
    """先 set_seed，再 env.reset()（不传 seed 给 ALE）。"""
    _set_poeworld_seed(seed)
    return env.reset(level_id=level_id)


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_patch_actions_for_game(game: str, language: str = "en") -> Optional[List[str]]:
    from mindstudio.subgoal_montezuma.prompt_paths import (
        load_game_prompt_settings,
        parse_patch_actions_list,
    )

    settings = load_game_prompt_settings(game, language)
    return parse_patch_actions_list(settings)


def _sampling_actions_for_policy(
    env_actions: Sequence[str],
    *,
    patch_actions: Optional[List[str]],
    use_patch: bool,
) -> List[str]:
    """Random 策略：优先在 patch_actions ∩ env.action_space() 上均匀采样。"""
    if use_patch and patch_actions:
        filtered = [a for a in patch_actions if a in env_actions]
        if filtered:
            return filtered
        missing = [a for a in patch_actions if a not in env_actions]
        print(
            f"[warning] patch_actions 均不在 env.action_space 中: {missing}; "
            "fallback to env.action_space()"
        )
    return list(env_actions)


def _parse_levels_arg(levels_arg: str) -> Optional[List[str]]:
    if levels_arg.strip().lower() == "all":
        return None
    return [x.strip() for x in levels_arg.split(",") if x.strip()]


def _strip_think(text: str) -> str:
    """移除 LLM 响应中的思考过程标记（如 DeepSeek-R1 的 <think>）"""
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_actions_from_llm_response(text: str, valid_actions: List[str]) -> List[str]:
    """从 LLM 响应中提取动作列表"""
    if not text:
        return []
    
    # 尝试解析 JSON 数组格式
    try:
        # 尝试找到 JSON 数组（可能包含在代码块中）
        json_match = re.search(r'\[[\s\S]*?\]', text)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                actions = [str(a).upper().strip().strip('"\'') for a in parsed]
                # 过滤出有效动作
                filtered = [a for a in actions if a in valid_actions]
                if filtered:
                    return filtered
    except Exception:
        pass
    
    # 回退：使用正则表达式提取动作
    # 转义特殊字符
    escaped_actions = [re.escape(a) for a in valid_actions]
    pattern = r'\b(' + '|'.join(escaped_actions) + r')\b'
    actions_found = re.findall(pattern, text.upper())
    return [a.upper() for a in actions_found if a.upper() in valid_actions]


def _player_xy_from_state(state: Any) -> Tuple[Optional[int], Optional[int]]:
    """从结构化 state.objects 中取玩家像素坐标（OCAtari：type 含 Player）。"""
    if not isinstance(state, dict):
        return None, None
    for o in state.get("objects") or []:
        if not isinstance(o, dict):
            continue
        t = str(o.get("type") or o.get("category") or "").upper()
        if "PLAYER" in t:
            x, y = o.get("x"), o.get("y")
            if x is not None and y is not None:
                return int(x), int(y)
    return None, None


def _load_llm_planner_probe_sequence(args: Any, actions: List[str]) -> List[str]:
    """
    与 predefined 相同：从 Python 文件加载动作列表；未指定时默认「整段 action_space 各出现一次」。
    """
    path = getattr(args, "llm_planner_probe_sequence_file", None) or None
    name = getattr(args, "llm_planner_probe_sequence_name", None) or None
    if path or name:
        if not path or not name:
            raise ValueError(
                "llm_planner probe 序列需同时指定 --llm-planner-probe-sequence-file 与 "
                "--llm-planner-probe-sequence-name（与 predefined 一致）"
            )
        import importlib.util

        spec = importlib.util.spec_from_file_location("llm_planner_probe_seq", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"无法加载 probe 序列文件: {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, name):
            raise ValueError(f"probe 序列文件中不存在变量: {name}")
        seq = getattr(mod, name)
        if not isinstance(seq, list):
            raise ValueError("probe 序列必须是 list")
        out = [str(x).upper().strip() for x in seq]
    else:
        out = list(actions)
    valid = set(actions)
    bad = [a for a in out if a not in valid]
    if bad:
        raise ValueError(f"probe 序列含非法动作（不在当前 action_space）: {bad[:20]}")
    return out


def _run_llm_planner_probe_rollout(
    env: Any,
    *,
    probe_sequence: List[str],
    actions: List[str],
    reset_level_id: Optional[str],
    session_seed: int,
    step_as_legacy: Any,
    debug: bool = False,
) -> Tuple[List[Any], str, Dict[str, Any]]:
    """
    一次 reset（poe-world 风格：set_seed + reset 不传 ALE seed），再按 predefined 方式顺序执行 probe_sequence。
    不在动作之间 reset；若 terminated/truncated 则提前结束。
    """
    from games.core.interface import StepTransition

    _ = actions  # 已在加载时校验
    _reset_env_poeworld(env, level_id=reset_level_id, seed=session_seed)
    transitions: List[StepTransition] = []
    lines: List[str] = [
        "Probe rollout: ONE reset, then actions run in order (same as --action-policy predefined).",
        "States chain across steps; this is NOT one reset per action.",
    ]
    t = 0
    for action in probe_sequence:
        state = env.get_state()
        _obs, reward, terminated, truncated, info = env.step(action)
        next_state = env.get_state()
        info = dict(info or {})
        info.pop("prev_state", None)
        tr = StepTransition(
            t=t,
            action=action,
            state=state,
            next_state=next_state,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            events=[],
            info=info,
        )
        transitions.append(tr)
        x0, y0 = _player_xy_from_state(state)
        x1, y1 = _player_xy_from_state(next_state)
        lines.append(
            f"- t={t} action={action} r={reward} term={terminated} trunc={truncated} "
            f"player ({x0},{y0})->({x1},{y1})"
        )
        t += 1
        if terminated or truncated:
            lines.append(f"(probe ended early: terminated={terminated} truncated={truncated})")
            break
    if debug:
        head = "\n".join(lines[:40])
        print(f"[llm_planner] probe rollout (trunc):\n{head}\n...")

    probe_steps_json = [step_as_legacy(tr) for tr in transitions]
    meta = {
        "llm_planner_probe_rollout": True,
        "llm_planner_probe_seed": session_seed,
        "llm_planner_probe_action_count": len(probe_sequence),
        "llm_planner_probe_steps": probe_steps_json,
    }
    report_lines = "\n".join(lines)
    pj = json.dumps(probe_steps_json, ensure_ascii=False, default=str)
    cap = 28000
    if len(pj) > cap:
        pj = pj[:cap] + "\n... (truncated for LLM prompt)"
    report_text = (
        f"{report_lines}\n\n## Probe transitions JSON (full list in session.meta.llm_planner_probe_steps)\n{pj}"
    )
    return transitions, report_text, meta


def _capture_env_rgb_frame(env: Any) -> Optional[Any]:
    """
    取当前画面 RGB ndarray（uint8），**始终返回独立副本**。

    ALE 的 getScreenRGB() 往往复用同一块缓冲区：若只保存指针、在若干步后再 PIL 存盘，
    磁盘上多帧会变成「最后一帧」或彼此雷同。优先走 Gymnasium 的 render(rgb_array)（多为新数组），
    否则对 getScreenRGB 结果立即 copy。
    """
    import numpy as np

    def _finalize(arr: Any) -> Any:
        a = np.ascontiguousarray(arr)
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        return a.copy()

    try:
        f = env.render("rgb_array")
        if f is not None:
            return _finalize(f)
    except Exception:
        pass
    try:
        if hasattr(env, "_oc") and env._oc is not None:
            frame = env._oc.unwrapped.ale.getScreenRGB()
            if frame is not None and len(frame.shape) == 3:
                if frame.shape[0] < frame.shape[1]:
                    frame = np.transpose(frame, (1, 0, 2))
                return _finalize(frame)
        if hasattr(env, "_ocs") and env._ocs and len(env._ocs) > 0:
            oc = env._ocs[0]
            if hasattr(oc, "unwrapped") and hasattr(oc.unwrapped, "ale"):
                frame = oc.unwrapped.ale.getScreenRGB()
                if frame is not None and len(frame.shape) == 3:
                    if frame.shape[0] < frame.shape[1]:
                        frame = np.transpose(frame, (1, 0, 2))
                    return _finalize(frame)
            if hasattr(oc, "getScreenRGB"):
                frame = oc.getScreenRGB()
                if frame is not None and len(frame.shape) == 3:
                    if frame.shape[0] < frame.shape[1]:
                        frame = np.transpose(frame, (1, 0, 2))
                    return _finalize(frame)
    except Exception:
        pass
    return None


def _frame_to_data_url_png(frame: Any) -> Optional[str]:
    if frame is None:
        return None
    try:
        import base64
        from io import BytesIO

        import numpy as np
        from PIL import Image

        img_array = np.asarray(frame)
        if img_array.dtype != np.uint8:
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        buf = BytesIO()
        Image.fromarray(img_array).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None


def _llm_planner_call_deepinfra(
    *,
    system_text: str,
    user_text: str,
    image_data_url: Optional[str],
    model: str,
    temperature: float,
) -> str:
    """OpenAI 兼容 Chat（DeepInfra）；支持单张图。"""
    from openai import OpenAI

    api_key = os.environ.get("DEEPINFRA_API_KEY")
    if not api_key:
        raise RuntimeError("llm_planner 需要环境变量 DEEPINFRA_API_KEY")

    user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
    if image_data_url:
        user_content.append({"type": "image_url", "image_url": {"url": image_data_url}})

    client = OpenAI(api_key=api_key, base_url="https://api.deepinfra.com/v1/openai", timeout=300)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()


def _llm_planner_one_shot_sequence(
    *,
    args: Any,
    actions: List[str],
    init_state: Any,
    first_frame: Optional[Any],
    debug: bool,
    probe_rollout_report: Optional[str] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    LLM 一次性规划整段动作；返回 (动作列表, 可写入 session.meta 的摘要)。
    """
    action_space_str = ", ".join(actions)
    goal = (getattr(args, "llm_goal_text", "") or "").strip()
    if not goal:
        goal = (
            "Reach the game's objective (e.g. obtain the key, reach the exit, avoid fatal hazards). "
            "Output a coherent action sequence valid from the initial state."
        )
    init_scr = (getattr(args, "llm_init_screen_text", "") or "").strip()
    static_block = ""
    static_path = getattr(args, "llm_static_json", None)
    if static_path and os.path.isfile(static_path):
        with open(static_path, "r", encoding="utf-8") as sf:
            static_block = sf.read()
    max_n = max(1, int(getattr(args, "llm_plan_max_actions", 600)))

    probe_hint = ""
    if probe_rollout_report:
        probe_hint = (
            " Use the probe rollout section: it is ONE continuous episode (single reset), "
            "actions executed in order like a predefined list; use the step records and rewards."
        )
    system_text = (
        f"You are a planner for game '{args.game}'. "
        f"Output ONLY a JSON array of actions from this exact action set: [{action_space_str}]. "
        f"No prose outside the array. The array should be a plausible sequence to reach the stated goal, "
        f"at most {max_n} actions.{probe_hint}"
    )
    user_parts = [
        f"## Goal\n{goal}\n",
        f"## Initial screen / situation (text)\n{init_scr}\n" if init_scr else "",
        f"## Static layout / coordinates (JSON or text)\n{static_block}\n" if static_block else "",
        (
            f"## Probe rollout (single reset, predefined-style action list; full transitions below)\n"
            f"{probe_rollout_report}\n"
        )
        if probe_rollout_report
        else "",
        f"## Initial state for the planning episode (after probe, same seed reset to match this start)\n"
        f"{json.dumps(init_state, ensure_ascii=False, default=str)[:12000]}\n",
        f"Respond with a single JSON array only, e.g. [\"{actions[0]}\", \"NOOP\", ...]. Max length {max_n}.",
    ]
    user_text = "".join(user_parts)

    meta_extras: Dict[str, Any] = {
        "llm_planner_model": args.llm_model,
        "llm_plan_max_actions": max_n,
        "llm_plan_used_vision": bool(first_frame is not None and not bool(getattr(args, "no_llm_plan_vision", False))),
        "llm_static_json_path": os.path.abspath(static_path) if static_path else None,
        "llm_planner_probe_in_prompt": bool(probe_rollout_report),
    }

    image_url: Optional[str] = None
    if first_frame is not None and not bool(getattr(args, "no_llm_plan_vision", False)):
        image_url = _frame_to_data_url_png(first_frame)

    raw = _llm_planner_call_deepinfra(
        system_text=system_text,
        user_text=user_text,
        image_data_url=image_url,
        model=args.llm_model,
        temperature=args.llm_temperature,
    )
    cleaned = _strip_think(raw)
    if debug:
        print(f"[llm_planner] raw response (trunc 2000):\n{raw[:2000]}")

    seq = _extract_actions_from_llm_response(cleaned, actions)
    if len(seq) > max_n:
        seq = seq[:max_n]
    meta_extras["llm_planner_response_chars"] = len(raw)
    meta_extras["planned_action_count"] = len(seq)
    return seq, meta_extras


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect sessions for any game under games/")
    parser.add_argument("--game", type=str, required=True, help="game id, e.g. sokoban/gridworld/coinworld")
    parser.add_argument("--levels", type=str, default="all", help="comma separated level ids or 'all'")
    parser.add_argument("--num-sessions", type=int, default=1, help="sessions per level")
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="每个 session 的步数上限；若环境 terminated/truncated、或 predefined 动作用完会先结束。"
        "predefined 时会取 max(steps, 序列长度) 以免序列被截断。",
    )
    parser.add_argument("--seed", type=int, default=0, help="poe-world 对齐：seed Python/numpy RNG（不传 ALE reset(seed=)）")
    parser.add_argument("--dataset", type=str, default=None, help="dataset folder under games/<game>/datasets/ (default: auto-determined by action-policy)")
    parser.add_argument(
        "--restart-on-death",
        action="store_true",
        help="死亡后 reset 并继续采集，直到达到 --steps 或动作序列耗尽。",
    )
    parser.add_argument("--render", action="store_true", help="render (human) each step if supported (opens window)")
    parser.add_argument("--save-images", action="store_true", help="save frame images (first, last, and optionally intermediate)")
    parser.add_argument("--save-all-frames", action="store_true", help="save all frames (may generate many images)")
    parser.add_argument("--frame-interval", type=int, default=10, help="save frame every N steps (only if --save-images)")
    parser.add_argument(
        "--action-policy",
        type=str,
        default="random",
        choices=["random", "llm", "llm_planner", "custom", "predefined"],
        help=(
            "random | llm (每步/每批问 LLM) | llm_planner (默认一次 reset+probe 列表连续执行→再规划并执行) | "
            "custom | predefined"
        ),
    )
    parser.add_argument("--policy-file", type=str, help="path to custom policy file (Python file with select_action(state) function)")
    parser.add_argument("--sequence-file", type=str, help="path to action sequence file (Python file with action list variables, e.g. montezuma_actions_basic)")
    parser.add_argument("--sequence-name", type=str, help="name of the action sequence variable to use (e.g. montezuma_actions_basic)")
    parser.add_argument(
        "--env-name",
        type=str,
        default=None,
        help=(
            "覆盖 games/<game>/env.py 默认 env_name（poe-world 短名：Alien / Assault / Skiing / MontezumaRevenge）"
        ),
    )
    parser.add_argument(
        "--frameskip",
        type=int,
        default=None,
        help=(
            "覆盖 games/<game>/env.py 默认 frameskip（poe-world 对齐："
            "alien/montezuma=3，assault/skiing=1）。未指定则用 env 默认值"
        ),
    )
    # LLM policy 参数
    parser.add_argument("--llm-model", type=str, default="anthropic/claude-3-7-sonnet-latest", help="LLM model name for LLM policy")
    parser.add_argument("--llm-temperature", type=float, default=0.2, help="LLM temperature for LLM policy")
    parser.add_argument("--llm-history", type=int, default=5, help="steps of history to include in LLM prompt")
    parser.add_argument("--llm-batch", type=int, default=0, help="actions per LLM call (sequence length). Set 0 to let LLM decide. Default: 0")
    parser.add_argument("--debug-llm", action="store_true", help="print LLM prompt/response for debugging")
    # llm_planner：一次性规划（DeepInfra OpenAI 兼容 API，需 DEEPINFRA_API_KEY）
    parser.add_argument(
        "--llm-goal-text",
        type=str,
        default="",
        help="llm_planner：游戏目标说明（自然语言）。Montezuma 示例：拿到钥匙并前往出口/探索过关。",
    )
    parser.add_argument(
        "--llm-init-screen-text",
        type=str,
        default="",
        help="llm_planner：对当前初始画面/关卡的文字描述（可选）",
    )
    parser.add_argument(
        "--llm-static-json",
        type=str,
        default=None,
        help="llm_planner：静态坐标/地图等 JSON 文件路径，会写入 session.static 并传入 prompt",
    )
    parser.add_argument(
        "--llm-plan-max-actions",
        type=int,
        default=600,
        help="llm_planner：规划序列长度上限",
    )
    parser.add_argument(
        "--no-llm-plan-vision",
        action="store_true",
        help="llm_planner：不把首帧图像发给多模态模型（仅文本）",
    )
    parser.add_argument(
        "--no-llm-planner-probe",
        action="store_true",
        help="llm_planner：跳过 probe 阶段（不再先跑一段 predefined 风格动作列表）",
    )
    parser.add_argument(
        "--llm-planner-probe-sequence-file",
        type=str,
        default=None,
        help="llm_planner：probe 动作列表的 Python 文件（用法同 --sequence-file）；不配则 probe=当前 action_space 顺序各一次",
    )
    parser.add_argument(
        "--llm-planner-probe-sequence-name",
        type=str,
        default=None,
        help="llm_planner：probe 列表变量名（用法同 --sequence-name）",
    )
    args = parser.parse_args()

    root = repo_root()
    sys.path.insert(0, root)

    if args.action_policy == "predefined" and args.game == "montezumarevenge":
        if not args.sequence_file:
            args.sequence_file = os.path.join(
                root,
                "games",
                "action_lists",
                "actions_list_montezuma.py",
            )
        if not args.sequence_name:
            args.sequence_name = "montezuma_actions_basic17"

    from games.core.interface import StepTransition
    from games.core.session_schema import _step_as_legacy_friendly_dict, build_session, save_json
    from games.registry import available_games, make

    if args.game not in available_games():
        raise KeyError(f"unknown --game {args.game}. available={sorted(available_games().keys())}")

    # Render模式：
    # - 如果需要显示窗口，用human模式（同时可以通过ALE获取RGB保存图像）
    # - 如果只需要保存图像，用rgb_array模式
    # - 注意：OCAtari在human模式下也可以通过ALE获取RGB
    if args.render:
        render_mode = "human"  # 显示窗口，同时可以通过ALE获取RGB
    elif args.save_images or args.save_all_frames:
        render_mode = "rgb_array"
    else:
        render_mode = "none"
    
    make_kwargs: Dict[str, Any] = {}
    if args.env_name:
        make_kwargs["env_name"] = args.env_name
    if args.frameskip is not None:
        make_kwargs["frameskip"] = int(args.frameskip)
    env = make(args.game, render_mode=render_mode, **make_kwargs)
    
    # 如果需要在human模式下保存图像，确保可以访问ALE
    can_get_rgb_from_ale = False
    if args.render and (args.save_images or args.save_all_frames):
        if hasattr(env, "_oc") and env._oc is not None:
            try:
                # 测试是否可以获取RGB
                _ = env._oc.unwrapped.ale.getScreenRGB()
                can_get_rgb_from_ale = True
                print("[collect] Using ALE.getScreenRGB() for image capture in human mode")
            except Exception:
                print("[warning] Cannot get RGB from ALE, falling back to render('rgb_array')")
    
    # 加载动作策略
    action_policy = None
    action_sequence = None  # 用于 predefined 策略
    llm = None  # LLM 实例
    llm_action_buffer: List[str] = []  # LLM 动作缓冲区
    llm_history: List[Dict[str, Any]] = []  # LLM 历史记录
    original_action_policy = args.action_policy  # 保存原始值，用于目录命名和元数据
    patch_actions_for_random: Optional[List[str]] = None
    if original_action_policy == "random":
        patch_actions_for_random = _load_patch_actions_for_game(args.game)
        if patch_actions_for_random:
            print(
                f"[collect] random policy: sampling from patch_actions "
                f"({len(patch_actions_for_random)}): {patch_actions_for_random}"
            )
        else:
            print(
                "[collect] random policy: no [patch_actions] in prompt_settings; "
                "fallback to env.action_space()"
            )

    if args.action_policy == "llm":
        try:
            from baselines.worldcoder.llm_utils import LLM
            if not os.environ.get("DEEPINFRA_API_KEY"):
                print("[warning] DEEPINFRA_API_KEY not set; LLM calls will fail and fallback to random actions.")
                print("[warning] Data will still be saved to llm_sessions/ but actions will be random.")
            llm = LLM(default_args={"model": args.llm_model, "temperature": args.llm_temperature}, seed=args.seed)
            print(f"[collect] LLM policy initialized with model: {args.llm_model}, batch_size={args.llm_batch}")
        except ImportError as e:
            print(f"[error] Failed to import LLM utilities: {e}")
            print("[error] LLM policy requires baselines.worldcoder.llm_utils")
            raise
        except Exception as e:
            print(f"[error] Failed to initialize LLM: {e}")
            raise
    elif args.action_policy == "custom":
        if not args.policy_file:
            raise ValueError("--policy-file required when --action-policy=custom")
        import importlib.util
        spec = importlib.util.spec_from_file_location("custom_policy", args.policy_file)
        policy_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(policy_module)
        if not hasattr(policy_module, "select_action"):
            raise ValueError(f"Policy file {args.policy_file} must define select_action(state, action_space) function")
        action_policy = policy_module.select_action
        print(f"[collect] loaded custom policy from: {args.policy_file}")
    elif args.action_policy == "predefined":
        if not args.sequence_file:
            raise ValueError("--sequence-file required when --action-policy=predefined")
        if not args.sequence_name:
            raise ValueError("--sequence-name required when --action-policy=predefined")
        import importlib.util
        spec = importlib.util.spec_from_file_location("action_sequence", args.sequence_file)
        sequence_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sequence_module)
        if not hasattr(sequence_module, args.sequence_name):
            available = [name for name in dir(sequence_module) if not name.startswith("_") and isinstance(getattr(sequence_module, name), list)]
            raise ValueError(f"Sequence file {args.sequence_file} does not contain variable '{args.sequence_name}'. Available: {available}")
        action_sequence = getattr(sequence_module, args.sequence_name)
        if not isinstance(action_sequence, list):
            raise ValueError(f"Variable '{args.sequence_name}' in {args.sequence_file} is not a list")
        print(f"[collect] loaded predefined action sequence '{args.sequence_name}' from: {args.sequence_file} (length={len(action_sequence)})")
    elif args.action_policy == "llm_planner":
        if not os.environ.get("DEEPINFRA_API_KEY"):
            print(
                "[warn] llm_planner 使用 DeepInfra OpenAI 兼容 API，建议设置 DEEPINFRA_API_KEY；"
                "否则规划将失败。"
            )
        print(
            f"[collect] llm_planner: predefined-style probe rollout (unless --no-llm-planner-probe) "
            f"then one-shot plan + execute (model={args.llm_model}, max_actions={args.llm_plan_max_actions})"
        )
    try:
        all_levels = list(env.list_levels())
        target_levels = _parse_levels_arg(args.levels)
        if target_levels is None:
            target_levels = all_levels if all_levels else ["level0"]
        
        # 如果没有找到任何 level，使用 level0
        if not target_levels:
            target_levels = ["level0"]

        rng = random.Random(args.seed)
        # 注意：动作空间可能在 reset 之后才会准确，所以这里先获取一个初始值
        # 实际的动作空间会在每个 session 的 reset 之后重新获取
        initial_actions = list(env.action_space())
        if not initial_actions:
            raise RuntimeError(f"empty action_space for game={args.game}")

        # 根据 action-policy 决定保存目录
        if args.dataset is None:
            # 根据 action-policy 自动决定目录名（使用原始值，即使 LLM 回退到 random）
            if (
                original_action_policy == "random"
                and args.game == "montezumarevenge"
                and int(args.steps) == 1000
                and int(args.seed) == 0
            ):
                dataset_name = "random1000_sessions"
            elif original_action_policy == "random":
                dataset_name = "random_sessions"
            elif original_action_policy == "llm":
                dataset_name = "llm_sessions"
            elif original_action_policy == "custom":
                dataset_name = "custom_sessions"
            elif original_action_policy == "predefined":
                dataset_name = "predefined_sessions"
            elif original_action_policy == "llm_planner":
                dataset_name = "llm_planner_sessions"
            else:
                dataset_name = f"{original_action_policy}_sessions"
        else:
            dataset_name = args.dataset

        base_out = os.path.join(root, "games", args.game, "datasets", dataset_name)
        os.makedirs(base_out, exist_ok=True)

        for level_id in target_levels:
            # 如果 level_id 不在 all_levels 中，使用 level0（如果没有定义 level）
            if level_id not in all_levels:
                if not all_levels:
                    # 游戏没有定义任何 level，使用 level0
                    level_id = "level0"
                    print(f"[collect] game has no levels, using level0")
                else:
                    print(f"[collect] skip unknown level: {level_id}")
                    continue
            
            for i in range(args.num_sessions):
                # 准备输出目录和文件名
                ts = time.strftime("%Y%m%d_%H%M%S")
                # 每个 session 保存为一个文件夹
                session_name = f"session_{ts}_{i:03d}"
                session_dir = os.path.join(base_out, level_id, session_name)
                os.makedirs(session_dir, exist_ok=True)
                
                # frames 文件夹
                frames_dir = os.path.join(session_dir, "frames")
                os.makedirs(frames_dir, exist_ok=True)
                
                # 如果 level_id 是 level0 但游戏没有定义 level，传入 None
                reset_level_id = None if (level_id == "level0" and level_id not in all_levels) else level_id
                session_seed = args.seed + i
                probe_rollout_report: Optional[str] = None
                probe_meta: Dict[str, Any] = {}

                obs, info0 = _reset_env_poeworld(env, level_id=reset_level_id, seed=session_seed)

                # 在 reset 之后重新获取准确的动作空间
                env_actions = list(env.action_space())
                if not env_actions:
                    env_actions = initial_actions  # 如果获取失败，使用初始值
                actions = _sampling_actions_for_policy(
                    env_actions,
                    patch_actions=patch_actions_for_random,
                    use_patch=(original_action_policy == "random"),
                )
                if not actions:
                    raise RuntimeError(f"empty sampling action space for game={args.game}")

                # llm_planner：第一轮 = 与 predefined 相同，一次 reset 后按 probe 动作列表连续执行，整段 transition 进 meta；再同 seed reset 后规划
                if original_action_policy == "llm_planner" and not args.no_llm_planner_probe:
                    probe_seq = _load_llm_planner_probe_sequence(args, actions)
                    print(
                        f"[collect] llm_planner: probe rollout len={len(probe_seq)} "
                        f"(single reset, seed={session_seed})..."
                    )
                    _, probe_rollout_report, probe_meta = _run_llm_planner_probe_rollout(
                        env,
                        probe_sequence=probe_seq,
                        actions=actions,
                        reset_level_id=reset_level_id,
                        session_seed=session_seed,
                        step_as_legacy=_step_as_legacy_friendly_dict,
                        debug=args.debug_llm,
                    )
                    obs, info0 = _reset_env_poeworld(env, level_id=reset_level_id, seed=session_seed)

                init_state = env.get_state()
                
                transitions: List[StepTransition] = []
                done_reason = None

                # 保存首帧（独立 ndarray，避免 ALE getScreenRGB 缓冲区复用导致「全变成最后一帧」）
                first_frame: Optional[Any] = None
                if args.save_images or args.save_all_frames:
                    try:
                        first_frame = _capture_env_rgb_frame(env)
                        if first_frame is None:
                            print("[warning] failed to capture first frame for saving")
                    except Exception as e:
                        print(f"[warning] failed to render first frame: {e}")

                # llm_planner：未开 save-images 时仍抓取一帧供多模态规划
                if original_action_policy == "llm_planner" and first_frame is None and not args.no_llm_plan_vision:
                    first_frame = _capture_env_rgb_frame(env)

                static_for_session: Dict[str, Any] = {}
                llm_planner_meta_extra: Dict[str, Any] = dict(probe_meta)
                if original_action_policy == "llm_planner" and args.llm_static_json and os.path.isfile(args.llm_static_json):
                    try:
                        with open(args.llm_static_json, "r", encoding="utf-8") as sf:
                            static_for_session = json.load(sf)
                    except Exception as e:
                        print(f"[warn] llm_static_json load failed: {e}")
                if original_action_policy == "llm_planner":
                    try:
                        action_sequence, planner_meta = _llm_planner_one_shot_sequence(
                            args=args,
                            actions=actions,
                            init_state=init_state,
                            first_frame=first_frame,
                            debug=args.debug_llm,
                            probe_rollout_report=probe_rollout_report,
                        )
                        llm_planner_meta_extra.update(planner_meta)
                    except Exception as e:
                        print(f"[error] llm_planner LLM 调用失败: {e}")
                        continue
                    if not action_sequence:
                        print("[error] llm_planner: 未解析到有效动作，跳过本 session")
                        continue
                    sequence_index = 0
                    print(
                        f"[collect] llm_planner: got {len(action_sequence)} actions "
                        f"(model={args.llm_model})"
                    )

                death_count = 0
                lock_count = 0
                last_frame: Optional[Any] = None
                sequence_index = 0
                restart_count = 0   # predefined 模式下，死亡后重开的次数
                session_llm_action_buffer: List[str] = []  # 每个 session 的 LLM 动作缓冲区
                session_llm_history: List[Dict[str, Any]] = []  # 每个 session 的 LLM 历史记录
                llm_error_count = 0  # LLM 错误计数，用于避免频繁调用失败的 LLM

                step_budget = args.steps
                if action_sequence is not None:
                    # predefined / llm_planner：尽量把整段动作跑完
                    step_budget = max(args.steps, len(action_sequence))

                for t in range(step_budget):
                    state = env.get_state()
                    
                    # 选择动作
                    if action_policy:
                        action = action_policy(state, actions)
                    elif original_action_policy == "llm" and llm is not None:
                        # LLM 策略
                        if not session_llm_action_buffer:
                            # 如果连续错误太多，直接使用随机动作，避免频繁调用失败的 LLM
                            if llm_error_count >= 3:
                                action = rng.choice(actions)
                            else:
                                # 需要调用 LLM 获取新动作
                                history = session_llm_history[-args.llm_history:] if session_llm_history else []
                                
                                # 获取当前游戏截图（独立副本，避免 ALE 缓冲区复用）
                                current_frame = None
                                try:
                                    current_frame = _capture_env_rgb_frame(env)
                                except Exception as e:
                                    if args.debug_llm:
                                        print(f"[warning] Failed to get frame for LLM: {e}")
                                
                                # 构建 LLM prompt
                                game_name = args.game
                                action_space_str = ", ".join(actions)
                                
                                system_text = (
                                    f"You are controlling a {game_name} game agent. "
                                    f"Available actions: {action_space_str}. "
                                    f"Return a JSON array of actions, e.g. [\"{actions[0]}\", \"{actions[1]}\", ...]. "
                                    f"Choose actions that make progress toward the game's goal."
                                )
                                
                                max_len = max(1, args.steps - t)
                                if args.llm_batch <= 0:
                                    system_text += f" You can return 1 to {max_len} actions. Choose an appropriate number based on the situation."
                                else:
                                    system_text += f" Return exactly {args.llm_batch} actions."
                                
                                # 构建用户消息内容（包含文本和图像）
                                user_content = []
                                
                                # 添加文本内容
                                # 将history删除，太长了可能影响性能 f"Recent history (last {len(history)} steps):\n{history}\n\n"
                                text_content = (
                                    f"Current game state:\n{state}\n\n"
                                    f"Available actions: {action_space_str}\n"
                                    f"Respond with a JSON array of actions."
                                )
                                user_content.append({"type": "text", "text": text_content})
                                
                                # 如果有图像，添加到内容中
                                image_added = False
                                image_base64_length = 0
                                if current_frame is not None:
                                    try:
                                        import numpy as np
                                        import base64
                                        from io import BytesIO
                                        from PIL import Image
                                        
                                        # 确保图像格式正确
                                        img_array = current_frame.copy()
                                        if img_array.dtype != np.uint8:
                                            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                        
                                        # 转换为 PIL Image
                                        pil_image = Image.fromarray(img_array)
                                        
                                        # 转换为 base64
                                        buffered = BytesIO()
                                        pil_image.save(buffered, format="PNG")
                                        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
                                        image_base64_length = len(img_base64)
                                        
                                        # 添加到内容中
                                        image_item = {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/png;base64,{img_base64}"
                                            }
                                        }
                                        user_content.append(image_item)
                                        image_added = True
                                        
                                        if args.debug_llm:
                                            print(f"[LLM] Image successfully encoded:")
                                            print(f"  - Image shape: {img_array.shape}")
                                            print(f"  - PNG size: {len(buffered.getvalue())} bytes")
                                            print(f"  - Base64 length: {image_base64_length} chars")
                                            print(f"  - Full URL length: {len(image_item['image_url']['url'])} chars")
                                            print(f"  - Image item added to user_content at index {len(user_content)-1}")
                                    except Exception as e:
                                        if args.debug_llm:
                                            print(f"[warning] Failed to encode image for LLM: {e}")
                                        import traceback
                                        traceback.print_exc()
                                else:
                                    if args.debug_llm:
                                        print(f"[LLM] No frame available, using text-only prompt")
                                
                                # 构建 prompt（始终使用数组格式，即使只有文本）
                                prompt = [
                                    {"role": "system", "content": system_text},
                                    {"role": "user", "content": user_content},
                                ]
                                
                                if args.debug_llm:
                                    print(f"\n[LLM prompt system] (step {t})")
                                    print(system_text)
                                    print(f"\n[LLM prompt user] (step {t})")
                                    print(f"Total content items: {len(user_content)}")
                                    for idx, item in enumerate(user_content):
                                        item_type = item.get("type", "unknown")
                                        if item_type == "text":
                                            text = item.get("text", "")
                                            print(f"  [{idx}] TEXT: {len(text)} chars")
                                            print(f"      Preview: {text[:100]}...")
                                        elif item_type == "image_url":
                                            url = item.get("image_url", {}).get("url", "")
                                            url_prefix = url[:80] if len(url) > 80 else url
                                            print(f"  [{idx}] IMAGE_URL:")
                                            print(f"      URL length: {len(url)} chars")
                                            print(f"      URL prefix: {url_prefix}...")
                                            print(f"      ✓ Image item confirmed at position {idx}")
                                    
                                    # 验证 prompt 结构
                                    print(f"\n[LLM prompt structure verification]")
                                    print(f"  - Prompt has {len(prompt)} messages")
                                    print(f"  - User message content type: {type(prompt[1]['content'])}")
                                    if isinstance(prompt[1]['content'], list):
                                        print(f"  - User content is a list with {len(prompt[1]['content'])} items")
                                        for idx, item in enumerate(prompt[1]['content']):
                                            print(f"    [{idx}] type={item.get('type')}, has image_url={('image_url' in item)}")
                                    else:
                                        print(f"  - User content is NOT a list (this is wrong for image input!)")
                                    
                                    if image_added:
                                        print(f"\n[LLM] ✓✓✓ IMAGE CONFIRMED IN PROMPT ✓✓✓")
                                        print(f"  - Image base64 length: {image_base64_length} chars")
                                        print(f"  - Image should be at index 1 in user_content")
                                    else:
                                        print(f"\n[LLM] ⚠⚠⚠ NO IMAGE IN PROMPT ⚠⚠⚠")
                                
                                try:
                                    resp = llm(prompt)
                                    raw_text = resp.choices[0].message.content if resp.choices else ""
                                    text = _strip_think(raw_text)
                                    
                                    if args.debug_llm:
                                        print(f"\n[LLM response] (step {t})")
                                        print(raw_text)
                                        print(f"\n[LLM response cleaned] (step {t})")
                                        print(text)
                                    
                                    # 提取动作
                                    extracted_actions = _extract_actions_from_llm_response(text, actions)
                                    
                                    if extracted_actions:
                                        if args.llm_batch > 0:
                                            # 如果指定了 batch_size，只取前 batch_size 个
                                            session_llm_action_buffer = extracted_actions[:args.llm_batch]
                                        else:
                                            # 如果让 LLM 决定，使用所有提取到的动作（最多不超过剩余步数）
                                            session_llm_action_buffer = extracted_actions[:max_len]
                                        llm_error_count = 0  # 重置错误计数
                                    else:
                                        # 如果没有提取到动作，使用随机动作
                                        fallback_len = args.llm_batch if args.llm_batch > 0 else 1
                                        session_llm_action_buffer = [rng.choice(actions) for _ in range(fallback_len)]
                                        llm_error_count += 1
                                        if args.debug_llm:
                                            print(f"[warning] No actions extracted, using random: {session_llm_action_buffer}")
                                except Exception as e:
                                    llm_error_count += 1
                                    fallback_len = args.llm_batch if args.llm_batch > 0 else 1
                                    session_llm_action_buffer = [rng.choice(actions) for _ in range(fallback_len)]
                                    if llm_error_count <= 3:  # 只在前几次错误时打印
                                        print(f"[warning] LLM error at step {t} (error_count={llm_error_count}), fallback to random: {e}")
                                    elif llm_error_count == 4:
                                        print(f"[warning] LLM failed {llm_error_count} times, will use random actions for remaining steps")
                        
                        # 从缓冲区获取动作
                        action = session_llm_action_buffer.pop(0) if session_llm_action_buffer else rng.choice(actions)
                    elif action_sequence is not None:
                        # 使用预定义的动作序列
                        if sequence_index < len(action_sequence):
                            action = action_sequence[sequence_index]
                            sequence_index += 1
                        else:
                            # 序列用完后，直接结束当前 session（不再回退随机动作）
                            done_reason = "predefined_exhausted"
                            break
                    else:
                        action = rng.choice(actions)
                    
                    _, reward, terminated, truncated, info = env.step(action)
                    next_state = env.get_state()
                    
                    # 更新 LLM 历史记录
                    if original_action_policy == "llm" and llm is not None:
                        session_llm_history.append({
                            "state": state,
                            "action": action,
                            "next_state": next_state,
                            "reward": reward,
                            "terminated": terminated,
                        })
                    
                    # 渲染（显示窗口）
                    if args.render and render_mode == "human":
                        env.render("human")
                    
                    # 保存图像（与首帧相同：独立快照，避免 ALE 缓冲区复用）
                    frame_to_save: Optional[Any] = None
                    if args.save_images or args.save_all_frames:
                        try:
                            frame = _capture_env_rgb_frame(env)
                            if frame is not None:
                                last_frame = frame
                                should_save = False
                                if args.save_all_frames:
                                    should_save = True
                                elif args.save_images:
                                    if terminated or truncated:
                                        should_save = True
                                    elif (t + 1) % args.frame_interval == 0:
                                        should_save = True
                                if should_save:
                                    frame_to_save = frame
                        except Exception as e:
                            print(f"[warning] failed to render frame at step {t}: {e}")

                    info = dict(info or {})
                    info.pop("prev_state", None)

                    # 检测死亡/失败
                    is_death = False
                    is_lock = False
                    if terminated:
                        # 检查是否是胜利（reward > 0 或 done_reason 为 "win"）
                        if reward <= 0 and info.get("result") != "win":
                            is_death = True
                            death_count += 1
                    # 对于 Sokoban 等游戏，检测 lock 状态（无法完成）
                    if info.get("result") == "lock" or (terminated and reward == 0 and not is_death):
                        is_lock = True
                        lock_count += 1

                    transitions.append(
                        StepTransition(
                            t=t,
                            action=action,
                            state=state,
                            next_state=next_state,
                            reward=float(reward),
                            terminated=bool(terminated),
                            truncated=bool(truncated),
                            events=[],
                            info=info,
                        )
                    )
                    
                    # 保存中间帧（如果启用）
                    if frame_to_save is not None:
                        try:
                            import numpy as np
                            from PIL import Image
                            frame_idx = t + 1  # step 0 是首帧，step 1 是第一步后
                            frame_path = os.path.join(frames_dir, f"frame_{frame_idx:05d}.png")
                            if isinstance(frame_to_save, np.ndarray):
                                # 确保图像格式正确
                                img_array = frame_to_save.copy()
                                # PIL.Image.fromarray 期望 (height, width, channels) 格式
                                # 大部分游戏已经返回正确格式，不需要自动转置
                                # 确保是uint8类型
                                if img_array.dtype != np.uint8:
                                    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                Image.fromarray(img_array).save(frame_path)
                        except Exception as e:
                            print(f"[warning] failed to save frame at step {t}: {e}")
                    
                    if terminated:
                        if reward > 0 or info.get("result") == "win":
                            done_reason = "win"
                            break
                        # predefined 默认死亡后续跑；其它策略仅在显式开启 --restart-on-death 时续跑。
                        should_restart = (
                            (action_sequence is not None and original_action_policy == "predefined")
                            or bool(args.restart_on_death)
                        )
                        if should_restart:
                            restart_count += 1
                            try:
                                restart_seed = args.seed + i + restart_count
                                _, _ = _reset_env_poeworld(
                                    env, level_id=reset_level_id, seed=restart_seed
                                )
                            except Exception:
                                _, _ = env.reset(level_id=reset_level_id)
                            env_actions = list(env.action_space())
                            if not env_actions:
                                env_actions = initial_actions
                            actions = _sampling_actions_for_policy(
                                env_actions,
                                patch_actions=patch_actions_for_random,
                                use_patch=(original_action_policy == "random"),
                            )
                            done_reason = f"{original_action_policy}_restart_after_death"
                            continue
                        done_reason = "death"
                        break
                    if truncated:
                        done_reason = "truncated"
                        break

                # 保存 JSON 文件到 session 目录
                session_json_path = os.path.join(session_dir, f"{session_name}.json")
                # 同时保存 last_session.json 到 level 目录（向后兼容）
                level_dir = os.path.join(base_out, level_id)
                os.makedirs(level_dir, exist_ok=True)
                last_path = os.path.join(level_dir, "last_session.json")

                meta_collector: Dict[str, Any] = {
                    "collector": "scripts/collect_sessions.py",
                    "action_policy": original_action_policy,
                    "steps_limit": args.steps,
                    "restart_on_death": bool(args.restart_on_death),
                    "restart_count": restart_count,
                }
                if original_action_policy == "llm_planner":
                    meta_collector.update(llm_planner_meta_extra)

                session_obj = build_session(
                    game=args.game,
                    level_id=level_id,
                    seed=session_seed,  # Python/numpy RNG seed（poe-world 风格，非 ALE reset seed）
                    init_state=init_state,
                    transitions=transitions,
                    meta=meta_collector,
                    static=static_for_session,
                    done_reason=done_reason,
                    death_count=death_count,
                    lock_count=lock_count,
                )
                save_json(session_json_path, session_obj)
                save_json(last_path, session_obj)
                print(f"[collect] saved: {session_json_path} (steps={len(transitions)}, deaths={death_count}, locks={lock_count})")
                
                # 保存首帧和末帧到 frames 文件夹
                if args.save_images or args.save_all_frames:
                    try:
                        import numpy as np
                        from PIL import Image
                        
                        # 保存首帧
                        if first_frame is not None:
                            first_frame_path = os.path.join(frames_dir, "frame_00000.png")
                            if isinstance(first_frame, np.ndarray):
                                img_array = first_frame.copy()
                                # PIL.Image.fromarray 期望 (height, width, channels) 格式
                                # 确保是uint8类型
                                if img_array.dtype != np.uint8:
                                    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                Image.fromarray(img_array).save(first_frame_path)
                                print(f"[collect] saved first frame: {first_frame_path}")
                        
                        # 保存末帧
                        if last_frame is not None:
                            final_step = len(transitions)
                            last_frame_path = os.path.join(frames_dir, f"frame_{final_step:05d}.png")
                            if isinstance(last_frame, np.ndarray):
                                img_array = last_frame.copy()
                                # PIL.Image.fromarray 期望 (height, width, channels) 格式
                                # 确保是uint8类型
                                if img_array.dtype != np.uint8:
                                    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                Image.fromarray(img_array).save(last_frame_path)
                                print(f"[collect] saved last frame: {last_frame_path}")
                    except ImportError:
                        print("[warning] PIL/Pillow not installed, cannot save images. Install with: pip install Pillow")
                    except Exception as e:
                        print(f"[warning] failed to save images: {e}")

    finally:
        try:
            env.close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

