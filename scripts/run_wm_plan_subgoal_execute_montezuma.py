#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM 子目标规划 + 「一步前向」候选动作预览，对标后续 WM 版以统计省下的真实交互次数。

全局流程补充：
  - 在规划主循环前，默认多一次 **LLM 调用**：读取 reset 后真机快照与 v3 中 subgoal 语义，生成 `subgoal_completion_spec`，注入后续每步规划 USER 上下文。
  - 可选用 `--experience-file PATH`（建议 `.md`）：在同目录维护 **`stem.experience_state.json`**；任一宣称 **subgoal_i→subgoal_j**
    只在 `transitions` 里键 **`i_j`** 对应的一条正文（可被 LLM 纠错合并）；**死亡**/**recovery** 也各保留一条；默认 `game_axioms_zh`
    含「平台‑绳梯‑坐标‑防坠落」通则；每一步规划将该状态渲染后注入 USER 模板【0】。
  - 可用 `--subgoal-completion-spec-json` 跳过该 LLM；`--no-subgoal-completion-spec-llm` 关闭注入；`--subgoal-spec-prompt-path` 自定义开局 USER 模板。

  - **`--language {zh,en}`**：`zh` 使用 `mindstudio/prompts/`，`en` 使用 `mindstudio/prompts-en/` 下的同名默认模板（除非显式指定各 *-prompt-path）。

当前实现：

  - **--lookahead-mode real**：用 ALE 的 cloneSystemState（或 cloneState）+ restore 对每个候选动作在**同一真机状态下**做 hypothetical rollout，读出后果后恢复原状态；此时 **total_speculative_env_steps** 计入 ALE 上消耗的步数（含 FIRE 宏）。
  - **--lookahead-mode wm**：候选后果在**载入的世界模型**上 hypothetical 执行（不触碰 ALE）。两种后端：`--wm-backend exec_py`（沙箱 `.py` 的 `init_state/step`）；`--wm-backend poe`（PoEWorld `saved_checkpoints_*` + `WorldModel.sample_next_scene`，见 `mindstudio/poeworld_wm/`）。**total_speculative_env_steps** 含 FIRE 宏展开；poe 后端计 PoE `sample_next_scene` 调用次数。
  - **`--wm-lookahead-source`**：默认 **`current_real_state`**（用真机物体快照把 WM 摆到与当前局面一致，再对各候选动作做**并行**分支）。若用 `history_replay`，则是在 WM 里从 reset 重放整条 `real_history`——WM 与 ALE 动力学不一致时，重放后坐标会与真机差很多，**预览里的 NOOP/LEFT 等不是「真机当前坐标再走一步」**，而是「WM 自己状态上的并行试招终点」。
  - 两种模式均支持预览 horizon：`--fire-commit-chain-len K`（默认 8）时 **§3** 对每个候选先做 **首帧动作 + (K−1)×NOOP** 再读紧凑状态（与 FIRE 预览深度一致）；**真机 execution** 仍仅对 FIRE 族提交 K 步跳跃宏并在 history 记入 K 帧。
  - **`--compared-to-real`**（仅 `--lookahead-mode wm`）：每决策点比较「WM 对所选主动作的 player_xy 预测」与「真机在同一 FIRE 宏后的末尾 REAL 坐标」是否完全一致；跑完在 JSON / stderr 汇报 `wm_next_state_prediction_precision_vs_real`（按主动作分桶命中率 + 全局命中率 + 动作间未加权平均命中率）。
  - **`--lookahead-always`**：默认若 `llm_plan_queue` 非空则跳过本拍 WM/REAL 前瞻以省算力；加开后只要非死亡等待就每拍都跑前瞻（与队列是否还有待执行无关）。
  - **`--wm-real-branch-compare`**（仅 wm）：WM 候选表成功后，再以当前帧 ALE 快照跑一遍与各候选对齐的 REAL 分支表，**逐候选动作**比较 WM vs REAL 的 `player_xy`；汇总写入 `wm_vs_real_parallel_branch_prediction`（记入额外 `total_speculative_env_steps`）。
  - **`--max-planning-loop-iterations 0`**：与 **`--max-real-steps`** 相同（外层规划轮上限与真实步上限对齐）；需要更大封顶请显式传正数。
  - LLM 根据 §3 中各动作的预览自拟 subgoal 并选动作（或短序列，见 --llm-plan-chunk-steps）。
  - 小结 JSON：`total_committed_env_steps` 为真机步数；`total_speculative_env_steps` 在 real 模式下为 ALE 预览步，在 wm 模式下为 WM 预览步。

默认：物体列表若曾出现过场内 Key（OCAtari，非 HUD），随后该 Key 从列表中消失，则 **execution_success=True 并退出主循环**
（Ale 尚未 terminated 也可能触发）；`--no-success-on-field-key-vanish` 可关闭。

``--save-frames``：默认会在 **截取首帧 PNG（step_0000_INITIAL.png）与开局 snapshot 前先走一步 NOOP**，避免 ALE reset 后直接取 RGB 得到全黑图；若要与「纯 reset」逐像素对齐可加 ``--no-prime-noop-before-save-frames``。随后每个 **已提交的真机 env.step** 各写一张 ``step_<序号>_<动作>.png``（按文件名排序即时间顺序）。

默认 USER 模板随 **`--language`**：`zh` → `mindstudio/prompts/montezuma_llm_one_step_plan_v3.txt`，`en` → `mindstudio/prompts-en/` 下同文件名；开局 `subgoal_completion_spec` 模板默认同理。可用 `--llm-user-prompt-template-path` / `--subgoal-spec-prompt-path` 覆盖；one-step 模板传空字符串 `''` 则 planner 改用内置英文 Task+§1–§4。

示例（真实环境分支预览）：

  python scripts/run_wm_plan_subgoal_execute_montezuma.py \\
    --lookahead-mode real \\
    --max-real-steps 500 \\
    --seed 0 \\
    --save-frames \\
    --save-llm-prompts

示例（exec 沙箱 `.py` WM，需 `init_state`/`step`，与 `--wm-lookahead-source` 配合）：

  python scripts/run_wm_plan_subgoal_execute_montezuma.py \\
    --lookahead-mode wm --wm-backend exec_py \\
    --wm-path path/to/your_wm.py \\
    --wm-lookahead-source current_real_state \\
    --max-real-steps 500 --seed 0

示例（PoEWorld checkpoint：mindstudio.poeworld_wm 按 `PoEWorldLearner.synthesize_world_model` 加载各 `final.pickle`；
前瞻步用**当前真机物体快照→ObjList→WorldModel.sample_next_scene**）：

  python scripts/run_wm_plan_subgoal_execute_montezuma.py \\
    --lookahead-mode wm --wm-backend poe \\
    --poe-root /data/ydongbl/poe-world \\
    --poe-checkpoint-dir /data/ydongbl/poe-world/saved_checkpoints_MontezumaRevenge_basic17 \\
    --poe-obs-dataset-key MontezumaRevenge_basic17 \\
    --max-real-steps 500 --seed 0
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
for _path in (_repo_root, _script_dir):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from mindstudio.poeworld_wm.branch_table import build_poe_wm_one_step_branch_table  # noqa: E402
from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe  # noqa: E402
from mindstudio.subgoal_montezuma.llm_payload import (  # noqa: E402
    geometry_checkpoint_key_points,
    subgoal_execution_failures_key_points,
)

try:
    from mindstudio.montezuma_subgoal_is_done_registry import (
        advance_geometry_checkpoint,
        build_mindstu_history_from_trajectory_rows,
        build_runner_state,
        field_level_key_from_objects_snapshot,
    )
except Exception:  # noqa: BLE001 - 几何检查点为可选路径
    advance_geometry_checkpoint = None  # type: ignore[misc, assignment]
    build_mindstu_history_from_trajectory_rows = None  # type: ignore[misc, assignment]
    build_runner_state = None  # type: ignore[misc, assignment]
    field_level_key_from_objects_snapshot = None  # type: ignore[misc, assignment]


_MIND_PKG = os.path.join(_repo_root, "mindstudio")


def _prompt_assets_language_subdir(language: str) -> str:
    return "prompts-en" if str(language).lower() == "en" else "prompts"


def prompts_assets_directory(language: str) -> str:
    return os.path.join(_MIND_PKG, _prompt_assets_language_subdir(language))


def default_one_step_prompt_template_path(language: str) -> str:
    return os.path.join(
        prompts_assets_directory(language), "montezuma_llm_one_step_plan_v3.txt"
    )


def default_subgoal_spec_prompt_template_path(language: str) -> str:
    return os.path.join(
        prompts_assets_directory(language),
        "montezuma_subgoal_completion_spec_init_v1.txt",
    )


SUBGOAL_SPEC_SYSTEM_ZH = (
    "你是 Montezuma's Revenge 关卡几何与任务分解专家。"
    "只输出一份 UTF-8 JSON（不要 Markdown 代码块、不要前后解释文字），"
    "严格满足用户消息中的顶层字段要求，subgoals 覆盖 subgoal_1 到 subgoal_8。"
)

SUBGOAL_SPEC_SYSTEM_EN = (
    "You are an expert on Montezuma's Revenge geometry and hierarchical task decomposition. "
    "Return exactly ONE UTF-8 JSON object—no Markdown fences, no explanatory prose beyond JSON. "
    "Honor the user's top-level schema requirements; enumerate every subgoal_1 … subgoal_8."
)


DEFAULT_GAME_AXIOMS_ZH = (
    "Montezuma's Revenge：玩家在多层平台与梯子之间移动并可借助绳子攀爬/摆荡；坐标为**左上角原点**，"
    "**y 增大表示下移**。在正常站在某层平台台面时，player 的 y 通常在相应高度带内保持相对稳定。\n"
    "核心风险是**坠落**：任何使角色在无双稳支撑时继续顶向平台外缘（例如无脑连 RIGHT）、或在已明显下滑时再乱按 FIRE/方向跳，"
    "容易让 player.y 持续增大并脱离台面像素带——这类行为须在后续规划中规避；应优先依托 REAL 预览，用绳、梯或可控跳回到安全像素带。\n"
    "总结经验时始终以**具体坐标或 y/x 趋势线**佐证，不写空话。"
)


EXPERIENCE_MERGE_SYSTEM_ZH = (
    "你是同款游戏的战略笔记维护员。**只用简体中文**。\n"
    "游戏形态：玩家在平台上跳跃/行走，梯子与绳子常用于防跌落；**易导致坠落或未支撑跳跃的行为必须写明为禁忌**。\n"
    "用户给 **previous_merged_zh**（可能为空）与 **new_observation**（含坐标/动作的观测）。你需要："
    "在先前笔记基础上**纠错、合并**，并仅补充与坐标/阈值相关的新干货；**\n同一 task 的输出必须是一段连续叙述或极少的短分行**"
    "（禁止输出多版本列表或重复小节标题）。**\n整条 merged_text_zh 建议不超过 380 汉字**。\n"
    "你只输出一份 JSON：**{\"merged_text_zh\": \"……\"}**；不要 Markdown 围栏，不要额外键。"
)


EXPERIENCE_STATE_SCHEMA_VERSION = 3


def _default_experience_state() -> Dict[str, Any]:
    return {
        "schema_version": EXPERIENCE_STATE_SCHEMA_VERSION,
        "game_axioms_zh": DEFAULT_GAME_AXIOMS_ZH.strip(),
        "transitions": {},
        "death_and_falls_zh": "",
        "recovery_zh": "",
    }


def _experience_sidecar_json_path(primary_path: str) -> str:
    ap = os.path.abspath(primary_path)
    root, ext = os.path.splitext(ap)
    if ext.lower() in (".md", ".markdown"):
        return root + ".experience_state.json"
    return ap + ".experience_state.json"


def _load_experience_state_json(json_path: str) -> Dict[str, Any]:
    base = _default_experience_state()
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                if isinstance(raw.get("game_axioms_zh"), str) and raw["game_axioms_zh"].strip():
                    base["game_axioms_zh"] = raw["game_axioms_zh"].strip()
                if isinstance(raw.get("transitions"), dict):
                    base["transitions"] = {
                        str(k): "" if v is None else str(v) for k, v in raw["transitions"].items()
                    }
                for fld in ("death_and_falls_zh", "recovery_zh"):
                    if isinstance(raw.get(fld), str):
                        base[fld] = raw[fld].strip()
                try:
                    base["schema_version"] = int(raw.get("schema_version", EXPERIENCE_STATE_SCHEMA_VERSION))
                except Exception:
                    base["schema_version"] = EXPERIENCE_STATE_SCHEMA_VERSION
        except Exception:
            pass
    return base


def _save_experience_state_json(json_path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(json_path)) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)


def _transition_pair_sort_key(pair_key: str) -> Tuple[int, int]:
    try:
        a, b = pair_key.split("_", 1)
        return int(a), int(b)
    except Exception:
        return 999, 999


def _render_experience_state_for_prompt(state: Dict[str, Any], *, max_chars: int) -> str:
    lines: List[str] = []
    lines.append(
        "### 游戏规则与像素理解（可随时在 JSON 中改 game_axioms_zh）\n" + state.get("game_axioms_zh", "").strip()
    )
    tr = state.get("transitions") or {}
    if isinstance(tr, dict) and any(str(v).strip() for v in tr.values()):
        lines.append("\n### 宣称子目标转移要点（每一对仅 **一段**，写坐标/阈值/禁忌）")
        for pk in sorted(tr.keys(), key=_transition_pair_sort_key):
            body = str(tr.get(pk, "")).strip()
            if not body:
                continue
            ia, ib = pk.split("_", 1) if "_" in pk else ("?", "?")
            lines.append(f"\n**subgoal_{ia}→subgoal_{ib}：** {body}")
    dd = str(state.get("death_and_falls_zh", "")).strip()
    if dd:
        lines.append("\n### 跌落/死亡教训（单行合并纠错版）\n" + dd)
    rr = str(state.get("recovery_zh", "")).strip()
    if rr:
        lines.append("\n### 规划 Recovery 提要（单行合并纠错版）\n" + rr)
    blob = "\n".join(lines).strip()
    if len(blob) > max_chars:
        return blob[-max_chars:] + "\n\n…上文已省略（注入截尾）。"
    return blob or "（经验状态暂无正文。）"


def _write_experience_md_mirror(md_primary_path: str, state: Dict[str, Any], *, log_dir_note: str) -> None:
    """人类可读的镜像；机器以 sidecar JSON 为准。"""
    head = (
        "<!-- AUTO-GENERATED: 请以同目录 *.experience_state.json 为源；勿手改本节后指望自动合并 -->\n"
        f"# 经验快照\n# log_dir={log_dir_note}\n\n"
    )
    body = _render_experience_state_for_prompt(state, max_chars=64000)
    with open(md_primary_path, "w", encoding="utf-8") as fh:
        fh.write(head + body + "\n")


def _experience_merge_via_llm(
    *,
    task: str,
    transition_key: Optional[str],
    previous_text: str,
    observation: str,
    game_axioms_zh: str,
    api_key: str,
    model: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    prog: logging.Logger,
) -> Tuple[str, Optional[str]]:
    observation = observation.strip()
    if len(observation) > 10000:
        observation = observation[-10000:]
    user_pkg = json.dumps(
        {
            "task": task,
            "transition_key": transition_key,
            "game_axioms_zh": game_axioms_zh[:2500],
            "previous_merged_zh": previous_text.strip()[:4200],
            "new_observation": observation,
        },
        ensure_ascii=False,
        indent=2,
    )
    raw = ""
    try:
        raw = rpe._llm_chat_openai_compatible(
            system=EXPERIENCE_MERGE_SYSTEM_ZH,
            user=user_pkg,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=base_url,
            api_key=api_key,
            image_path=None,
        )
    except Exception as ex:
        prog.warning("experience merge llm failed task=%s err=%s", task, ex)
        return "", str(ex)
    parsed, perr = _extract_json_object_any(raw or "")
    if parsed is None:
        prog.warning("experience merge parse failed task=%s p=%s raw_head=%s", task, perr, (raw or "")[:400])
        return "", perr or "parse"
    mz = parsed.get("merged_text_zh")
    if not isinstance(mz, str) or not mz.strip():
        return "", "missing_merged_text_zh"
    return mz.strip(), None


FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE = (
    "你是关卡分析助手。根据下列语义子目标与复位后快照，"
    "为 **subgoal_1 至 subgoal_8** 各写一条可程序化近似的 completion 判据。\n\n"
    "硬性约定：玩家 bbox 均为**左上角坐标 (x,y)**，需给出 **player_top_left_xy**（x/y 可取 min/max）、"
    "**tolerance_px**；**player_wh_typical** 给出 w、h 的常见范围（因动作帧 w/h 可能变化）；"
    "可补充 history_signals_zh、object_signals_zh、is_done_predicate_hint_zh。\n"
    "**只输出一个 JSON 对象**：顶层含 schema_version, coordinate_notes, subgoals 数组；每个元素至少含 "
    '\"subgoal_id\"（如 subgoal_1）与 completion 对象。\n\n'
    "====== 语义子目标链 ======\n"
    "{subgoal_chain_text}\n\n"
    "====== final_goal ======\n"
    "{goal_text}\n\n"
    "====== 初始快照（JSON）======\n"
    "{initial_snapshot_json}\n"
)

FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN = (
    "You are a Montezuma's Revenge level analyst. Based on the semantic subgoal bullets below plus the "
    "post-reset REAL snapshot, write programmable-approximate completion criteria "
    "**for subgoal_1 through subgoal_8**.\n\n"
    "Hard rules: bbox origin is screen top-left. Include **player_top_left_xy** min/max envelopes, "
    "**tolerance_px**, and plausible **player_wh_typical**. Add **history_signals_en**, "
    "**object_signals_en**, **is_done_predicate_hint_en** when applicable.\n"
    "**Output only one JSON object** with schema_version + coordinate_notes + subgoals[] where each "
    "entry minimally contains `\"subgoal_id\"` plus a structured `completion` object.\n\n"
    "====== Semantic chain ======\n"
    "{subgoal_chain_text}\n\n"
    "====== Goal text ======\n"
    "{goal_text}\n\n"
    "====== Initial snapshot (JSON) ======\n"
    "{initial_snapshot_json}\n"
)


def _player_row_from_objects_snapshot(objects_snap: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    objs = objects_snap.get("objects")
    if not isinstance(objs, list):
        return None
    for o in objs:
        if not isinstance(o, dict):
            continue
        typ = str(o.get("type") or o.get("category") or "").upper()
        if "PLAYER" in typ:
            return dict(o)
    return None


def _truncate_object_list_inplace(objs_holder: Dict[str, Any], max_objects: int) -> None:
    if not isinstance(objs_holder, dict):
        return
    raw = objs_holder.get("objects")
    if not isinstance(raw, list) or len(raw) <= max_objects:
        return
    objs_holder["objects"] = raw[:max_objects]
    objs_holder["objects_truncated_tail_count"] = len(raw) - max_objects


def _bundle_initial_real_for_subgoal_spec(
    env_compact: Dict[str, Any], all_objects_snap: Dict[str, Any], *, max_objects: int = 96
) -> Dict[str, Any]:
    slim = json.loads(json.dumps(all_objects_snap, ensure_ascii=False, default=str))
    _truncate_object_list_inplace(slim, max_objects)
    prow = _player_row_from_objects_snapshot(all_objects_snap) or {}
    return {
        "REAL_env_compact": env_compact,
        "player_bbox_from_objects_best_effort": {
            k: prow.get(k) for k in ("type", "category", "x", "y", "w", "h", "rgb") if k in prow
        },
        "all_objects_truncated": slim,
    }


def _extract_json_object_any(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """从模型回复中拉出第一个 JSON object。"""
    if not text or not text.strip():
        return None, "empty_llm_reply"
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s, flags=re.IGNORECASE)
    s = s.strip()
    try:
        obj = json.loads(s)
        return (obj if isinstance(obj, dict) else None), None if isinstance(obj, dict) else "root_not_object"
    except Exception:
        pass
    idx = s.find("{")
    if idx < 0:
        return None, "no_curlybrace"
    depth = 0
    end = None
    for i, ch in enumerate(s[idx:], start=idx):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        return None, "unbalanced_braces"
    try:
        obj = json.loads(s[idx:end])
        return obj, None if isinstance(obj, dict) else "slice_not_object"
    except Exception as ex:
        return None, f"json_parse_failed: {ex}"


def _normalize_subgoal_completion_spec(parsed: Dict[str, Any]) -> Dict[str, Any]:
    sg = parsed.get("subgoals")
    if not isinstance(sg, list):
        return {"schema_version": parsed.get("schema_version", 0), "subgoals": [], "warnings": ["missing_subgoals_array"]}
    return parsed


def llm_infer_subgoal_completion_spec(
    *,
    goal_text: str,
    subgoal_chain_text: str,
    initial_bundle: Dict[str, Any],
    api_key: str,
    llm_model: str,
    llm_base_url: str,
    llm_temperature: float,
    max_tokens: int,
    prompt_body_template: str,
    system_prompt: str,
    prog: logging.Logger,
) -> Tuple[Dict[str, Any], str, Optional[str]]:
    """
    返回 (spec_dict, raw_model_text, error_or_none)。spec_dict 解析失败时为带 parse_error 外壳。
    """
    initial_json = json.dumps(initial_bundle, ensure_ascii=False, indent=2, default=str)
    user_msg = rpe._format_prompt_template(
        prompt_body_template,
        {
            "goal_text": goal_text,
            "subgoal_chain_text": subgoal_chain_text,
            "initial_snapshot_json": initial_json,
        },
    )
    raw = ""
    try:
        raw = rpe._llm_chat_openai_compatible(
            system=system_prompt,
            user=user_msg,
            model=llm_model,
            temperature=llm_temperature,
            max_tokens=max_tokens,
            base_url=llm_base_url,
            api_key=api_key,
            image_path=None,
        )
    except Exception as ex:
        prog.error("subgoal_completion_spec_llm_failed: %s", ex)
        return (
            {"parse_error": f"llm_exception:{ex}", "subgoals": []},
            raw,
            str(ex),
        )

    parsed, perr = _extract_json_object_any(raw or "")
    if parsed is None:
        prog.warning("subgoal_completion_spec parse failed: %s", perr)
        return (
            {"parse_error": perr or "unknown", "raw_head": (raw or "")[:2000], "subgoals": []},
            raw,
            perr,
        )
    normalized = _normalize_subgoal_completion_spec(parsed)
    return normalized, raw, None

def _normalize_llm_subgoal_id(parsed: Optional[str], raw_fallback: str = "") -> str:
    if parsed is None:
        p = ""
    else:
        p = str(parsed).strip()
    forced_map = {"下梯子到平台": "subgoal_1"}
    if p in forced_map:
        return forced_map[p]
    lowered = p.lower().replace("-", "_")
    m = re.search(r"subgoal[_\s-]?(\d+)", lowered, flags=re.I)
    if not m:
        m2 = re.search(r"subgoal[_\s-]?(\d+)", (raw_fallback or "").lower())
        if not m2:
            return lowered or "subgoal_unknown"
        return f"subgoal_{int(m2.group(1))}"
    return f"subgoal_{int(m.group(1))}"


def _subgoal_index_from_id(sg: str) -> Optional[int]:
    m = re.search(r"(\d+)\s*$", sg.replace("-", "_"))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _montezuma_subgoal1_platform_heuristic(
    snap_compact: Dict[str, Any], branch_compact: Dict[str, Any]
) -> Tuple[bool, Dict[str, Any]]:
    """
    是否在「梯子下完、已到下层平台带」的常见几何状态（左上角 y；DOWN 预览不再明显下降）。
    """
    px = snap_compact.get("player_xy")
    py: Optional[int] = None
    if isinstance(px, list) and len(px) >= 2:
        try:
            py = int(px[1])
        except Exception:
            py = None
    if py is None:
        return False, {"reason": "no_player_xy"}
    down = branch_compact.get("DOWN")
    y_after_down: Optional[int] = None
    if isinstance(down, dict) and isinstance(down.get("player_xy"), list) and len(down["player_xy"]) >= 2:
        try:
            y_after_down = int(down["player_xy"][1])
        except Exception:
            y_after_down = None

    y_plat = 114
    on_platform_band = py >= y_plat
    down_not_descend = False
    if y_after_down is not None:
        down_not_descend = y_after_down <= py + 1

    ok = bool(
        on_platform_band and down_not_descend and isinstance(down, dict) and "rollout_error" not in down
    )
    return ok, {
        "player_y": py,
        "down_preview_y": y_after_down,
        "y_platform_min_used": y_plat,
        "on_platform_band": on_platform_band,
        "down_preview_not_more_down": down_not_descend,
    }


def _write_subgoal_planning_failure_log(
    *,
    path: str,
    failed_sg: str,
    attempts_used: int,
    max_attempts: int,
    replay_prefix_summary: Dict[str, Any],
    analytic_lines: List[str],
    llm_tail: List[Dict[str, Any]],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    buf: List[str] = []
    buf.append(f"FAILED_SUBGOAL={failed_sg} attempts_used={attempts_used} max={max_attempts}\n")
    buf.append(json.dumps(replay_prefix_summary, ensure_ascii=False, indent=2, default=str))
    buf.append("\n--- ANALYSIS NOTE ---\n")
    buf.extend(analytic_lines)
    buf.append("\n--- LLM_TAIL (last steps metadata) ---\n")
    buf.append(json.dumps(llm_tail, ensure_ascii=False, indent=2, default=str))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(buf))


def _replay_prefix_in_env(env: Any, prefix: List[str], *, level: str, seed: int) -> None:
    env.reset(level_id=level, seed=seed)
    for a in prefix:
        env.step(a)


def _read_subgoal_semantic_block_from_plan_template(template_path: Optional[str]) -> str:
    """从与 v3 同构的模板中抽取 final_goal + subgoals 至【ACTION SEMANTICS】/ [ACTION SEMANTICS] 之前的正文；失败则返回空。"""
    if not template_path or not os.path.isfile(template_path):
        return ""
    try:
        with open(template_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return ""
    chunks: List[str] = []
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("【ACTION SEMANTICS】"):
            break
        if stripped.casefold().startswith("[action semantics]"):
            break
        chunks.append(ln)
    return "".join(chunks).strip()


def _montezuma_ale(env: Any) -> Optional[Any]:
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


def _ale_snapshot_modes(ale: Any) -> Tuple[str, Any]:
    if callable(getattr(ale, "cloneSystemState", None)):
        return "system", ale.cloneSystemState()
    if callable(getattr(ale, "cloneState", None)):
        return "ram", ale.cloneState()
    raise RuntimeError("ALE 不支持 cloneSystemState/cloneState，无法做无损一步分支预览")


def _ale_restore_modes(ale: Any, mode: str, snapshot: Any) -> None:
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


_FIRE_FAMILY_ACTIONS = frozenset({"FIRE", "LEFTFIRE", "RIGHTFIRE"})


def _micro_actions_for_fire_commit(primary: str, noop: str, chain_len: int) -> List[str]:
    """仅真机提交：**仅** FIRE 族在连续若干帧后以 NOOP 消化跳跃；其余动作永远是单步。

    「WM/REAL §3 分支预览」用 ``_micro_actions_for_branch_preview``。"""
    n = max(1, int(chain_len))
    if n <= 1 or primary not in _FIRE_FAMILY_ACTIONS:
        return [primary]
    return [primary] + [noop] * (n - 1)


def _micro_actions_for_branch_preview(primary: str, noop: str, chain_len: int) -> List[str]:
    """Hypothetical 分支：K>1 时首帧为该候选动作 + (K−1)×NOOP；§3 为最后一帧 compact。"""
    n = max(1, int(chain_len))
    if n <= 1:
        return [primary]
    return [primary] + [noop] * (n - 1)


def _normalize_player_xy_tuple(xy: Any) -> Optional[Tuple[int, int]]:
    if xy is None:
        return None
    try:
        if len(xy) != 2:
            return None
        return (int(xy[0]), int(xy[1]))
    except Exception:
        return None


def _finalize_wm_next_state_precision_report(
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
            "仅在 wm 前瞻成功当拍统计；K>1 时 §3 各候选预览为「首帧+(K−1)×NOOP」末帧。"
            "本统计只对真机提交了 K 帧跳跃宏的 FIRE 族，与同源 WM compact 对齐；非 FIRE（真机仅 1 微步）不计入。"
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


def _finalize_wm_real_branch_compare_report(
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
            "当 --fire-commit-chain-len K>1 时各候选亦为「首帧该动作+(K−1)×NOOP」后的紧凑状态。"
            "逐动作比较 WM vs REAL player_xy。"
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


def _build_real_one_step_branch_table(
    env: Any,
    actions: List[str],
    prog: logging.Logger,
    *,
    noop_action: str,
    fire_commit_chain_len: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, int]:
    """
    在当前真机状态下，对每个候选动作做 hypothetical rollout（可走多步 FIRE 宏），最后恢复状态。
    返回 (compact_by_action, full_rollout_by_action, snapshot_mode, error_or_empty, speculative_env_steps)
    """
    ale = _montezuma_ale(env)
    if ale is None:
        return {}, {}, "", "无法取得底层 ALE（需要 MontezumaRevengeEnv + OCAtari）", 0
    try:
        mode, snap0 = _ale_snapshot_modes(ale)
    except Exception as ex:
        return {}, {}, "", f"ALE clone 失败: {ex}", 0

    t0 = int(getattr(env, "_t", 0))
    compact: Dict[str, Any] = {}
    full_table: Dict[str, Any] = {}
    speculative_steps = 0
    fc_len = max(1, int(fire_commit_chain_len))

    for cand in actions:
        try:
            _ale_restore_modes(ale, mode, snap0)
            setattr(env, "_t", t0)
            micro = _micro_actions_for_branch_preview(cand, noop_action, fc_len)

            accumulated_reward = 0.0
            terminated_rollout_any = False
            truncated_rollout_any = False
            steps_done = 0
            last_term = False
            last_trunc = False

            for ma in micro:
                _st, r, terminated, truncated, _info = env.step(ma)
                speculative_steps += 1
                steps_done += 1
                accumulated_reward += float(r)
                last_term, last_trunc = bool(terminated), bool(truncated)
                terminated_rollout_any |= bool(terminated)
                truncated_rollout_any |= bool(truncated)
                if terminated or truncated:
                    break

            compact[cand] = rpe._compact_real_env_state(env)
            full_table[cand] = {
                "REAL_compact_after": compact[cand],
                "REAL_full_objects_after": rpe._real_env_all_objects_snapshot(env),
                "reward_rollout_sum": accumulated_reward,
                "reward_final_step_only": float(r),
                "terminated_rollout_any": terminated_rollout_any,
                "truncated_rollout_any": truncated_rollout_any,
                "terminated_final_step_only": bool(last_term),
                "truncated_final_step_only": bool(last_trunc),
                "micro_actions_simulated": list(micro[:steps_done]),
                "fire_commit_chain_len_requested": fc_len,
            }
        except Exception as ex:
            prog.warning("real lookahead branch %s failed: %s", cand, ex)
            compact[cand] = {"rollout_error": str(ex)}
            full_table[cand] = {"rollout_error": str(ex)}

    try:
        _ale_restore_modes(ale, mode, snap0)
        setattr(env, "_t", t0)
    except Exception as ex:
        return compact, full_table, mode, f"恢复 ALE 快照失败（严重）: {ex}", speculative_steps

    return compact, full_table, mode, "", speculative_steps


def _wm_brief_to_compact_branch_entry(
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
    return out


def _build_wm_one_step_branch_table(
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
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, int]:
    """
    在世界模型上对各候选动作做 hypothetical rollout（可走 FIRE 宏），不修改真实 ALE。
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
            return rpe._build_wm_state_from_real_snapshot(init_fn, real_objects_snapshot)
        st = init_fn()
        for h in real_history:
            step_fn(st, h)
        return st

    for cand in actions:
        try:
            st = _init_branch_state()
            micro = _micro_actions_for_branch_preview(cand, noop_action, fc_len)
            steps_done = 0
            for ma in micro:
                step_fn(st, ma)
                speculative_steps += 1
                steps_done += 1

            brief = rpe._wm_brief_snapshot(wm_ns, st)
            c_ent = _wm_brief_to_compact_branch_entry(brief, lives_fallback=lives_fb)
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


def _format_llm_real_lookahead_user_markdown(p: Dict[str, Any]) -> str:
    traj = p.get("full_REAL_trajectory_so_far") or []
    traj_blob = json.dumps(traj if isinstance(traj, list) else [], ensure_ascii=False, indent=2, default=str)

    current_json = json.dumps(
        {
            "goal": p.get("goal"),
            "current_plan": p.get("current_plan"),
            "subgoal_completion_spec": p.get("subgoal_completion_spec"),
            "real_step_index": p.get("real_step_index"),
            "executed_action_history_length": p.get("executed_action_history_length"),
            "executed_action_history": p.get("executed_action_history"),
            "history_tail_actions_only": p.get("history_tail_actions_only"),
            "current_subgoal_hint": p.get("current_subgoal_hint"),
            "geometry_checkpoint": p.get("geometry_checkpoint"),
            "engine_hints": p.get("engine_hints"),
            "fire_commit_chain_len": p.get("fire_commit_chain_len"),
            "REAL_trajectory_summary": p.get("REAL_trajectory_summary"),
            "CURRENT_REAL_all_objects": p.get("CURRENT_REAL_all_objects"),
            "REAL_env_compact_at_plan_time": p.get("REAL_env_compact_at_plan_time"),
            "last_step_REAL_env_feedback": p.get("last_step_REAL_env_feedback"),
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    gkp_blob = json.dumps(
        geometry_checkpoint_key_points(p.get("geometry_checkpoint")),
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    fkp_blob = json.dumps(
        subgoal_execution_failures_key_points(p.get("subgoal_execution_failures_recent")),
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    _def_note = (
        "下列每个候选动作为：在当前同步状态下对世界模型 WM 做 hypothetical rollout 后的紧凑结果；"
        "不写入真机 trajectory；统计上计作 WM step 次数而非 ALE 预览步。"
        if p.get("lookahead_predictions_are_wm")
        else (
            "下列每个候选动作为：从当前帧起在真实仿真器上做一步 hypothetical step 后的结果；"
            "仿真后已恢复原状态，尚未在真实 trajectory 上执行。"
        )
    )
    cand_inner: Dict[str, Any] = {
        "lookahead_engine": p.get("lookahead_engine"),
        "fire_commit_chain_len": p.get("fire_commit_chain_len"),
        "wm_lookahead_source": p.get("wm_lookahead_source"),
        "lookahead_note": p.get("lookahead_note") or _def_note,
        "allowed_actions_in_order": p.get("allowed_actions_in_order") or [],
        "action_semantics": p.get("action_semantics") or {},
        "candidate_actions_one_step_REAL_predictions": p.get("candidate_actions_one_step_REAL_predictions") or {},
        "candidate_actions_one_step_REAL_full_predictions": p.get("candidate_actions_one_step_REAL_full_predictions")
        or {},
    }
    if p.get("candidate_actions_one_step_WM_predictions") is not None:
        cand_inner["candidate_actions_one_step_WM_predictions"] = p.get("candidate_actions_one_step_WM_predictions")
    if p.get("candidate_actions_one_step_WM_full_predictions") is not None:
        cand_inner["candidate_actions_one_step_WM_full_predictions"] = p.get("candidate_actions_one_step_WM_full_predictions")
    candidates_blob = json.dumps(cand_inner, ensure_ascii=False, indent=2, default=str)

    s3_hdr = (
        "## 3. Candidate Actions（必须从 allowed_actions_in_order 中选；后果为 **WM 世界模型** hypothetical 预览，非真机 ALE）\n"
        if p.get("lookahead_predictions_are_wm")
        else "## 3. Candidate Actions（必须从 allowed_actions_in_order 中选；后果为 REAL hypothetical 预览）\n"
    )

    return (
        "## 1. FULL REAL TRAJECTORY SO FAR（先据此规划）\n"
        "```json\n"
        f"{traj_blob}\n"
        "```\n\n"
        "## 2. 当前真机状态、目标与上一步反馈（**geometry_checkpoint 完整对象在本节；【2b】【2c】为同拍可读要点**）\n"
        "```json\n"
        f"{current_json}\n"
        "```\n\n"
        "## 2b. 几何检查点要点（JSON 数组；与 【2】中 geometry_checkpoint 同拍）\n"
        "```json\n"
        f"{gkp_blob}\n"
        "```\n\n"
        "## 2c. 近期 subgoal 执行失败要点（JSON 数组；原始块见 payload.subgoal_execution_failures_recent；每条末至多 **10** 条已提交步）\n"
        "```json\n"
        f"{fkp_blob}\n"
        "```\n\n"
        f"{s3_hdr}"
        "动作含义：LEFT/RIGHT 左右；UP/DOWN 梯子/绳；FIRE 跳；LEFTFIRE/RIGHTFIRE 左/右跳。\n"
        "```json\n"
        f"{candidates_blob}\n"
        "```\n\n"
        "## 4. 输出格式\n"
        "只输出 JSON。单步规划：{\"action\":\"ACTION_NAME\"}；可为子目标+短序列："
        "{\"subgoal\":\"...\",\"actions\":[\"A1\"]}\n"
    )


def _fit_llm_real_lookahead_user_markdown(structured: Dict[str, Any], *, max_body_chars: int) -> Tuple[str, Dict[str, Any]]:
    payload = json.loads(json.dumps(structured, ensure_ascii=False, default=str))
    traj = payload.get("full_REAL_trajectory_so_far")
    if not isinstance(traj, list):
        traj = []

    dropped_trajectory = 0

    def _render() -> str:
        cur = dict(payload)
        cur["full_REAL_trajectory_so_far"] = traj
        return _format_llm_real_lookahead_user_markdown(cur)

    md = _render()
    while len(md) > max_body_chars and len(traj) > 8:
        chunk = max(1, min(32, len(traj) // 4))
        traj = traj[chunk:]
        dropped_trajectory += chunk
        md = _render()

    payload["full_REAL_trajectory_so_far"] = traj
    notes: Dict[str, Any] = {}
    if dropped_trajectory:
        notes["full_REAL_trajectory_steps_dropped_oldest"] = dropped_trajectory

    objs_holder = payload.get("CURRENT_REAL_all_objects")
    olist: Optional[List[Any]] = None
    if isinstance(objs_holder, dict):
        olist = objs_holder.get("objects")  # type: ignore[assignment]

    md = _render()
    trim_tail = 0
    while len(md) > max_body_chars and isinstance(olist, list) and len(olist) > 16:
        cut = max(1, len(olist) // 10)
        del olist[-cut:]
        trim_tail += cut
        if isinstance(objs_holder, dict):
            objs_holder["objects_tail_removed_for_budget"] = trim_tail
        md = _render()

    if trim_tail:
        notes["objects_tail_removed_for_budget"] = trim_tail

    full_preds = payload.get("candidate_actions_one_step_REAL_full_predictions")
    if len(md) > max_body_chars and full_preds:
        payload["candidate_actions_one_step_REAL_full_predictions"] = {
            "omitted_for_prompt_budget": True,
            "note": "精简版仍在 candidate_actions_one_step_REAL_predictions 中。",
        }
        notes["candidate_actions_one_step_REAL_full_predictions_omitted_for_budget"] = True
        md = _render()

    if len(md) > max_body_chars:
        md = md[:max_body_chars]
        notes["markdown_hard_truncated"] = True

    if notes:
        payload["prompt_budget_notes"] = notes
    return md, payload


def _v3_candidate_actions_one_step_real_world(
    full_preds: Any,
    compact_preds: Any,
) -> Any:
    """
    v3 模板用 `{candidate_actions_one_step_real_world}`。
    budget 裁剪会把 REAL_full 换成仅占位的 dict，但在 Python 里仍为 truthy，
    若写 `full or compact` 会错误选用占位 dict，导致 §3 完全没有各动作预览。
    """
    if isinstance(full_preds, dict) and full_preds.get("omitted_for_prompt_budget"):
        return compact_preds or {}
    return full_preds or compact_preds or {}


def _build_llm_user_message_real_lookahead(
    user_payload: Dict[str, Any],
    *,
    max_json_chars: int,
    prompt_template: Optional[str] = None,
    plan_chunk_steps: int = 1,
) -> Tuple[str, Dict[str, Any]]:
    body, trimmed = _fit_llm_real_lookahead_user_markdown(user_payload, max_body_chars=max(4096, max_json_chars))
    if prompt_template:
        # montezuma_llm_one_step_plan_v3.txt 等模板占位符
        trimmed["CURRENT_REAL_state"] = {
            "REAL_env_compact_at_plan_time": trimmed.get("REAL_env_compact_at_plan_time"),
            "CURRENT_REAL_all_objects": trimmed.get("CURRENT_REAL_all_objects"),
            "allowed_actions_in_order": trimmed.get("allowed_actions_in_order"),
            "goal": trimmed.get("goal"),
            "current_plan": trimmed.get("current_plan"),
            "current_subgoal_hint": trimmed.get("current_subgoal_hint"),
            "geometry_checkpoint": trimmed.get("geometry_checkpoint"),
            "engine_hints": trimmed.get("engine_hints"),
            "last_step_REAL_env_feedback": trimmed.get("last_step_REAL_env_feedback"),
        }
        trimmed["geometry_checkpoint_key_points"] = geometry_checkpoint_key_points(trimmed.get("geometry_checkpoint"))
        trimmed["subgoal_execution_failures_key_points"] = subgoal_execution_failures_key_points(
            trimmed.get("subgoal_execution_failures_recent") or []
        )
        trimmed["candidate_actions_one_step_real_world"] = _v3_candidate_actions_one_step_real_world(
            trimmed.get("candidate_actions_one_step_REAL_full_predictions"),
            trimmed.get("candidate_actions_one_step_REAL_predictions"),
        )
        trimmed["subgoal_completion_spec"] = trimmed.get("subgoal_completion_spec") or {}
        trimmed["accumulated_experience_md"] = str(trimmed.get("accumulated_experience_md") or "").strip() or "（尚无累积经验。）"
        user_only = rpe._format_prompt_template(prompt_template, trimmed)
        return user_only, trimmed

    if plan_chunk_steps > 1:
        task_line = (
            f"Pick up to {plan_chunk_steps} next REAL env actions toward a short subgoal inferred from §1–§3.\n"
        )
        reply_line = (
            f'Reply ONLY JSON: {{"subgoal":"SHORT_SUBGOAL","actions":["ACTION_1"]}} '
            f"with 1..{plan_chunk_steps} exact action strings from §3.\n\n"
        )
    else:
        task_line = "Pick exactly one next REAL env action.\n"
        reply_line = 'Reply ONLY JSON: {"action":"ACTION_NAME"}.\n\n'
    exp_txt = str(trimmed.get("accumulated_experience_md") or "").strip()
    exp_prefix = ""
    if exp_txt and not exp_txt.startswith("（未启用 --experience-file"):
        cap = min(len(exp_txt), max(8000, max(4096, max_json_chars) // 2))
        exp_prefix = "## 【0 EXPERIENCE MD】\n" + exp_txt[:cap] + "\n\n---\n\n"
    hdr = "## Task\n" + task_line + reply_line
    return exp_prefix + hdr + body, trimmed

    parser = argparse.ArgumentParser(description="LLM subgoal planner：REAL/Wm 候选一步预览（REAL 已实现）")
    parser.add_argument(
        "--lookahead-mode",
        choices=["real", "wm"],
        default="real",
        help="real：ALE 快照候选 rollout；wm：世界模型前瞻（--wm-backend exec_py 需 --wm-path；poe 需 --poe-checkpoint-dir）",
    )
    parser.add_argument(
        "--wm-path",
        type=str,
        default="",
        help="--lookahead-mode wm 且 --wm-backend exec_py：沙箱执行 WM 的 .py（需 init_state、step）",
    )
    parser.add_argument(
        "--wm-backend",
        type=str,
        choices=["exec_py", "poe"],
        default="exec_py",
        help="wm：exec_py=执行 --wm-path；poe=加载 PoEWorld saved_checkpoints_*（见 --poe-checkpoint-dir）",
    )
    parser.add_argument(
        "--poe-root",
        type=str,
        default="",
        help="wm+poe：poe-world 仓库根目录；默认可用环境变量 POE_WORLD_ROOT",
    )
    parser.add_argument(
        "--poe-checkpoint-dir",
        type=str,
        default="",
        help="wm+poe：含 player/skull/.../final.pickle 的目录（通常即 saved_checkpoints_MontezumaRevenge_basic17）",
    )
    parser.add_argument(
        "--poe-obs-dataset-key",
        type=str,
        default="MontezumaRevenge_basic17",
        help="wm+poe：data/atari.py 的 obs 标识，用于 init ObjModelLearner（与 checkpoint 的 obs_suffix 一致）",
    )
    parser.add_argument(
        "--no-poe-det-world-model",
        action="store_true",
        help="wm+poe：PoE sample_next_scene 使用随机采样（默认 det=True）",
    )
    parser.add_argument(
        "--poe-provider",
        type=str,
        default="deepinfra",
        help="wm+poe：openai_hf_interface.choose_provider（仅初始化 LLM cache 时用）",
    )
    parser.add_argument(
        "--wm-lookahead-source",
        type=str,
        choices=["history_replay", "current_real_state"],
        default="current_real_state",
        help=(
            "wm：每轮分支起点。默认 current_real_state：用当前真机物体快照对齐 WM 后再试各候选（与真机坐标可比）。"
            "history_replay：init_state 后在 WM 内逐步重放 real_history（WM≠ALE 时易严重漂移，一般仅调试 WM 动力学）。"
        ),
    )
    parser.add_argument("--game", type=str, default="montezumarevenge")
    parser.add_argument("--level", type=str, default="default")
    parser.add_argument("--max-real-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--real-success-mode",
        type=str,
        choices=["reward_on_terminated_step", "episode_total_reward_positive"],
        default="reward_on_terminated_step",
    )
    parser.add_argument(
        "--single-step-fallback",
        type=str,
        choices=["noop", "random", "stop"],
        default="noop",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--language",
        choices=["zh", "en"],
        default="zh",
        help=(
            "Prompt pack language: zh → mindstudio/prompts；en → mindstudio/prompts-en。"
            "--llm-user-prompt-template-path / --subgoal-spec-prompt-path 显式传入时仍可覆盖。"
        ),
    )

    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen3-Next-80B-A3B-Instruct")
    parser.add_argument("--llm-temperature", type=float, default=0.2)
    parser.add_argument("--llm-max-tokens", type=int, default=4092)
    parser.add_argument(
        "--llm-plan-chunk-steps",
        type=int,
        default=1,
        help="每次 LLM 调用最多输出的连续动作数（v3 prompt 约定为 1）",
    )
    parser.add_argument(
        "--fire-commit-chain-len",
        type=int,
        default=8,
        help=(
            "（1）真机：仅 FIRE 族跳跃宏（默认 8=首跃 +7×NOOP）。"
            "（2）§3 WM/REAL 预览：K>1 时每候选皆为首帧动作+(K−1)×NOOP；K=1 则单步。"
        ),
    )
    parser.add_argument(
        "--compared-to-real",
        action="store_true",
        help=(
            "仅 --lookahead-mode wm：每决策点在真机按同一 FIRE 宏提交后，比较末尾 REAL player_xy 与该拍 WM 对"
            "所选主动作的预测；结束时输出 next state 坐标完全命中率（按动作分桶 + 合计）。"
        ),
    )
    parser.add_argument(
        "--lookahead-always",
        action="store_true",
        help=(
            "默认可lookahead时若上一拍 LLM 队列仍有待执行动作则跳过前瞻；"
            "加此选项后只要不是死亡等待就每拍都跑前瞻（仍会多耗 WM/快照算力）。"
        ),
    )
    parser.add_argument(
        "--wm-real-branch-compare",
        action="store_true",
        help=(
            "仅 --lookahead-mode wm：WM 候选表成功后，再对当前真机状态跑一次 ALE 快照 REAL 分支表，"
            "逐候选比较 WM vs REAL 的 player_xy（与 FIRE 宏一致）；并入 total_speculative 与 JSON 汇总。"
        ),
    )
    parser.add_argument("--llm-base-url", type=str, default="https://api.deepinfra.com/v1/openai")
    parser.add_argument("--llm-api-key-env", type=str, default="DEEPINFRA_API_KEY")
    parser.add_argument(
        "--llm-goal-text",
        type=str,
        default="",
    )
    parser.add_argument(
        "--llm-current-plan-text",
        type=str,
        default=(
            "大目标：拿钥匙等高阶任务。根据当前场面在 current_plan 链中自取当前 subgoal。"
        ),
    )
    parser.add_argument(
        "--llm-user-prompt-template-path",
        type=str,
        default=None,
        help=(
            f"默认使用仓库内 v3 one-step prompt；传空字符串 '' 则改用内置英文 Task+Markdown 用户消息。"
            " 默认：<repo>/mindstudio/prompts/ 或 prompts-en/ 下 montezuma_llm_one_step_plan_v3.txt（随 --language）"
        ),
    )
    parser.add_argument("--llm-include-current-frame-image", action="store_true")
    parser.add_argument("--llm-context-max-chars", type=int, default=26000)
    parser.add_argument("--llm-max-trajectory-steps", type=int, default=0)

    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--save-frames-dir", type=str, default=None)
    parser.add_argument(
        "--no-prime-noop-before-save-frames",
        action="store_true",
        help=(
            "使用 --save-frames 写入 step_0000_INITIAL.png 前默认先执行一步 NOOP 刷新 ALE 像素缓冲 "
            "(否则首张图常为全黑/「无画面」)；本开关禁用该预处理。"
        ),
    )
    parser.add_argument("--save-llm-prompts", action="store_true")
    parser.add_argument("--save-llm-prompts-dir", type=str, default=None)
    parser.add_argument("--progress-log", type=str, default=None)
    parser.add_argument(
        "--log-dir",
        type=str,
        default="",
        help="默认：<repo>/planning_exec_logs/subgoal_montezuma_<时间戳>/",
    )
    parser.add_argument("--out-json", type=str, default=None)

    parser.add_argument(
        "--no-subgoal-completion-spec-llm",
        action="store_true",
        help="跳过开局生成 subgoal 完成条件的 LLM；不在 prompt 注入 spec（或使用 --subgoal-completion-spec-json）",
    )
    parser.add_argument(
        "--subgoal-completion-spec-json",
        type=str,
        default="",
        help="直接从 JSON 文件加载开局 subgoal_completion_spec，跳过该局 spec LLM",
    )
    parser.add_argument(
        "--subgoal-spec-prompt-path",
        type=str,
        default=None,
        help=(
            "开局 spec LLM 的 USER 模板（占位符 goal_text/subgoal_chain_text/initial_snapshot_json）；"
            "默认 <repo>/mindstudio/prompts/ 或 prompts-en/montezuma_subgoal_completion_spec_init_v1.txt（随 --language）；传 '' 使用内置兜底模板"
        ),
    )
    parser.add_argument(
        "--llm-subgoal-spec-max-tokens",
        type=int,
        default=6144,
        help="开局 subgoal-completion-spec LLM 的 max_tokens",
    )
    parser.add_argument(
        "--llm-subgoal-spec-temperature",
        type=float,
        default=0.1,
        help="开局 spec LLM temperature",
    )
    parser.add_argument(
        "--max-plan-attempts-per-subgoal",
        type=int,
        default=100,
        help="对同一 normalized subgoal_* 的规划 LLM 最大调用次数，超过则记规划失败并重放检查点恢复",
    )
    parser.add_argument(
        "--max-subgoal-recovery-cycles",
        type=int,
        default=3,
        help="单局内允许对上述失败执行「回放 + 再规划」的次数，超过则结束并报错",
    )
    parser.add_argument(
        "--max-planning-loop-iterations",
        type=int,
        default=0,
        help=(
            "主规划循环外层迭代上限（日志里 planner_i / parallel_branch_end_xy 与此对齐；"
            "0=与 --max-real-steps 相同。需要更大兜底请显式传正整数（旧版曾为 max(5000,25×max-real-steps)）。"
        ),
    )

    parser.add_argument(
        "--experience-file",
        type=str,
        default="",
        help=(
            "若非空（建议 xxx.md）：在旁生成 **xxx.experience_state.json**。"
            "每次宣称 subgoal 切换 / 死亡掉命 / recovery 触发一次合并式 LLM：**每个转移键、死亡、recovery 各自只保留一段**"
            "（新观测会纠错旧文）；镜像 md 自动生成。跨局可共用同一路径。"
        ),
    )
    parser.add_argument(
        "--experience-inject-max-chars",
        type=int,
        default=14000,
        help="将状态渲染为注入 Planner 的正文上限（非原始 JSON）。",
    )
    parser.add_argument(
        "--experience-llm-max-tokens",
        type=int,
        default=704,
        help="经验合并 LLM 的 max_tokens（输出仅限 {\"merged_text_zh\":...}）。",
    )
    parser.add_argument(
        "--experience-llm-temperature",
        type=float,
        default=0.15,
        help="经验总结 LLM temperature。",
    )

    parser.add_argument(
        "--no-geom-subgoal-checkpoints",
        action="store_true",
        help="禁用 v5 prompt 同源的几何 subgoal is_done 检查点（掉命时不按已通过子目标前缀重放到 env）",
    )
    parser.add_argument(
        "--no-success-on-field-key-vanish",
        action="store_true",
        help="关闭启发式：场上 Key（非 HUD）曾出现在物体列表后又消失时，仍将本 execution_success 视作通关并退出",
    )

    args = parser.parse_args()

    if bool(getattr(args, "compared_to_real", False)) and args.lookahead_mode != "wm":
        print("[error] --compared-to-real 仅能与 --lookahead-mode wm 同时使用", file=sys.stderr)
        return 2

    if bool(getattr(args, "wm_real_branch_compare", False)) and args.lookahead_mode != "wm":
        print("[error] --wm-real-branch-compare 仅能与 --lookahead-mode wm 同时使用", file=sys.stderr)
        return 2

    if args.lookahead_mode == "wm":
        if args.wm_backend == "exec_py" and not str(args.wm_path).strip():
            print("[error] --wm-backend exec_py 需要非空的 --wm-path", file=sys.stderr)
            return 2
        if args.wm_backend == "poe":
            _proot = str(args.poe_root or os.environ.get("POE_WORLD_ROOT", "")).strip()
            default_poe = "/data/ydongbl/poe-world"
            if not _proot:
                _proot = default_poe if os.path.isdir(default_poe) else ""
            if not _proot or not os.path.isdir(_proot):
                print(
                    "[error] --wm-backend poe 需要 --poe-root 或环境变量 POE_WORLD_ROOT 指向 poe-world 目录",
                    file=sys.stderr,
                )
                return 2
            _pck = str(args.poe_checkpoint_dir).strip()
            if not _pck:
                _pck = os.path.join(_proot, "saved_checkpoints_MontezumaRevenge_basic17")
            if not os.path.isdir(_pck):
                print(
                    f"[error] PoE checkpoint 目录不存在: {_pck}（请传 --poe-checkpoint-dir）",
                    file=sys.stderr,
                )
                return 2

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from games.registry import make

    api_key = os.environ.get(args.llm_api_key_env, "").strip()
    if not api_key:
        print(f"[error] 需要环境变量 {args.llm_api_key_env}", file=sys.stderr)
        return 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.log_dir:
        log_dir = os.path.abspath(args.log_dir)
    else:
        log_dir = os.path.join(_repo_root, "planning_exec_logs", f"subgoal_montezuma_{ts}")
    os.makedirs(log_dir, exist_ok=True)

    if args.save_frames_dir:
        frames_dir = os.path.abspath(args.save_frames_dir)
        os.makedirs(frames_dir, exist_ok=True)
    elif args.save_frames:
        frames_dir = os.path.join(log_dir, f"frames_{ts}")
        os.makedirs(frames_dir, exist_ok=True)
    else:
        frames_dir = None

    if frames_dir and not args.quiet:
        print(f"[frames] 将 PNG 帧保存到目录: {os.path.abspath(frames_dir)}", file=sys.stderr, flush=True)
        print(
            "[frames] 命名：step_0000_INITIAL.png 为开局首帧（默认已前置一步 NOOP 避免黑屏），"
            "之后每提交一步为 step_<0001…>_<动作>.png；在文件浏览器中按文件名排序即可浏览全流程。",
            file=sys.stderr,
            flush=True,
        )

    env_render_mode = "rgb_array" if frames_dir else "none"
    env = make(args.game, render_mode=env_render_mode)  # type: ignore[arg-type]
    try:
        env.reset(level_id=args.level, seed=args.seed)
        env_actions = list(env.action_space())
        preferred = ["NOOP", "UP", "DOWN", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE"]
        actions = [a for a in preferred if a in env_actions]
        if not actions:
            print("[error] 空动作空间", file=sys.stderr)
            return 2
    except Exception as e:
        print(f"[error] 无法创建环境: {e}", file=sys.stderr)
        return 2

    noop_action = "NOOP" if "NOOP" in actions else actions[0]

    init_fn: Any = None
    step_fn: Any = None
    wm_ns: Optional[Dict[str, Any]] = None
    wm_code_raw = ""
    wm_path_abs = ""
    poe_world_model: Any = None
    poe_learner: Any = None
    poe_cfg: Any = None
    if args.lookahead_mode == "wm":
        if args.wm_backend == "exec_py":
            from mindstudio.agent.evaluation import _safe_exec_wm

            wm_path_abs = os.path.abspath(str(args.wm_path).strip())
            if not os.path.isfile(wm_path_abs):
                print(f"[error] 找不到 WM 文件: {wm_path_abs}", file=sys.stderr)
                return 2
            with open(wm_path_abs, "r", encoding="utf-8") as fh:
                wm_code_raw = fh.read()
            wm_ns = _safe_exec_wm(wm_code_raw)
            if wm_ns is None:
                print("[error] WM 代码无法执行（语法/运行错误）", file=sys.stderr)
                return 2
            init_fn = wm_ns.get("init_state")
            step_fn = wm_ns.get("step")
            if not callable(init_fn) or not callable(step_fn):
                print("[error] WM 缺少 init_state() 或 step()", file=sys.stderr)
                return 2
        else:
            poe_root = str(args.poe_root or os.environ.get("POE_WORLD_ROOT", "")).strip()
            if not poe_root:
                poe_root = "/data/ydongbl/poe-world"
            poe_ck = str(args.poe_checkpoint_dir).strip()
            if not poe_ck:
                poe_ck = os.path.join(poe_root, "saved_checkpoints_MontezumaRevenge_basic17")
            if poe_root not in sys.path:
                sys.path.insert(0, poe_root)
            wm_path_abs = os.path.abspath(poe_ck)
            try:
                from mindstudio.poeworld_wm.loader import load_poe_world_model

                poe_world_model, poe_cfg, poe_learner = load_poe_world_model(
                    poe_root=poe_root,
                    checkpoint_folder=poe_ck,
                    obs_dataset_key=str(args.poe_obs_dataset_key),
                    det_world_model=not bool(args.no_poe_det_world_model),
                    provider=str(args.poe_provider),
                )
            except Exception as ex:
                print(f"[error] 加载 PoE WorldModel 失败: {ex}", file=sys.stderr)
                return 2

    def _log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    progress_log_path = args.progress_log or os.path.join(log_dir, f"subgoal_progress_{ts}.log")
    prog = rpe._setup_progress_logger(progress_log_path)

    llm_prompt_dir: Optional[str] = None
    if args.save_llm_prompts_dir:
        llm_prompt_dir = os.path.abspath(args.save_llm_prompts_dir)
        os.makedirs(llm_prompt_dir, exist_ok=True)
    elif args.save_llm_prompts:
        llm_prompt_dir = os.path.join(log_dir, f"llm_prompts_{ts}")
        os.makedirs(llm_prompt_dir, exist_ok=True)

    llm_user_prompt_template: Optional[str] = None
    template_resolved: Optional[str] = None
    if args.llm_user_prompt_template_path is None:
        template_resolved = os.path.abspath(default_one_step_prompt_template_path(args.language))
    elif str(args.llm_user_prompt_template_path).strip() == "":
        template_resolved = None
    else:
        template_resolved = os.path.abspath(args.llm_user_prompt_template_path)

    if template_resolved and os.path.isfile(template_resolved):
        with open(template_resolved, "r", encoding="utf-8") as f:
            llm_user_prompt_template = f.read()
        prog.info("llm_user_prompt_template_path=%s", template_resolved)
    elif template_resolved:
        prog.warning("找不到 prompt 模板文件，改用内置英文用户消息: %s", template_resolved)
        template_resolved = None

    llm_frame_image_dir: Optional[str] = None
    if args.llm_include_current_frame_image:
        llm_frame_image_dir = os.path.join(llm_prompt_dir or log_dir, f"llm_frames_{ts}")
        os.makedirs(llm_frame_image_dir, exist_ok=True)

    _lang = str(args.language).lower()
    goal_txt = (args.llm_goal_text or "").strip() or (
        (
            "Advance toward the key in Montezuma's Revenge; mitigate obvious hazards; "
            "choose actions using §3 WM candidate previews."
            if _lang == "en"
            else "在 Montezuma's Revenge 中向钥匙推进并规避明显危险；结合 §3 候选预览（WM）选动作。"
        )
        if args.lookahead_mode == "wm"
        else (
            "Advance toward the key in Montezuma's Revenge; choose actions using REAL branch previews."
            if _lang == "en"
            else "在 Montezuma's Revenge 中向钥匙推进并规避明显危险；结合 REAL 分支表选动作。"
        )
    )

    if args.lookahead_mode == "wm":
        if args.wm_backend == "poe":
            _log(
                "[plan] lookahead-mode=wm backend=poe：每轮用**当前真机物体快照**构造 PoE ObjList，"
                "再对各候选在 checkpoint WorldModel 上并行 rollout（忽略 --wm-lookahead-source 的 history 语义）。"
            )
            prog.info(
                "subgoal poe wm lookahead log_dir=%s checkpoint_dir=%s obs_dataset_key=%s",
                log_dir,
                wm_path_abs,
                args.poe_obs_dataset_key,
            )
        else:
            _log(
                f"[plan] lookahead-mode=wm backend=exec_py：每轮 LLM 前在 exec WM 上作候选 rollout"
                f"（--wm-lookahead-source={args.wm_lookahead_source}）。"
            )
            prog.info("subgoal wm lookahead log_dir=%s wm_path=%s", log_dir, wm_path_abs)
    else:
        _log("[plan] lookahead-mode=real：每轮 LLM 前对全部候选动作做真实一步预览（ALE 快照）。")
        prog.info("subgoal real lookahead log_dir=%s", log_dir)

    prog.info(
        "prompt_assets language=%s dir=%s",
        str(args.language).lower(),
        prompts_assets_directory(str(args.language)),
    )

    if bool(getattr(args, "compared_to_real", False)):
        prog.info(
            "wm_vs_real_next_xy: enabled (--compared-to-real)；§3 WM K=%s 时各候选=首帧+(K−1)×%s；"
            "坐标命中率统计仅 FIRE 宏（见 skipped_non_fire…）。",
            max(1, int(args.fire_commit_chain_len)),
            noop_action,
        )

    if bool(getattr(args, "wm_real_branch_compare", False)):
        prog.info(
            "wm_real_branch_compare: enabled (--wm-real-branch-compare)；WM 成功后追加整表 ALE 快照 REAL "
            "并逐候选比 player_xy（额外计入 total_speculative_env_steps）。"
        )

    real_history: List[str] = []
    rng = random.Random(args.seed + 31)

    execution_success = False
    execution_exit_reason: Optional[str] = None
    death_like = False
    total_reward = 0.0
    last_term = False
    step_error: Optional[str] = None
    llm_steps: List[Dict[str, Any]] = []
    llm_plan_queue: List[str] = []
    llm_plan_id = 0
    current_llm_subgoal: Optional[str] = None

    total_speculative = 0
    total_speculative_time_s = 0.0

    wm_next_state_precision_buckets: Dict[str, Dict[str, int]] = {}
    wm_next_state_precision_skips: collections.Counter[str] = collections.Counter()

    wm_real_branch_buckets: Dict[str, Dict[str, int]] = {}
    wm_real_branch_skips: collections.Counter[str] = collections.Counter()
    wm_real_branch_rounds_all_eight_exact = 0
    wm_real_branch_rounds_full_eight_pairs = 0

    if args.lookahead_mode == "wm":
        if args.wm_backend == "poe":
            sys_m = (
                "You are a short-horizon planner for Montezuma's Revenge. "
                "§3 uses **PoEWorld checkpoint predictions** from the current REAL object snapshot "
                "(not pygame WM). Prefer REAL §2 when PoE disagrees."
                ' Reply with ONLY JSON: {"subgoal":"...","actions":["ACTION"]}.'
            )
        else:
            sys_m = (
                "You are a short-horizon planner for Montezuma's Revenge. "
                "The USER Markdown includes (§1) REAL trajectory, (§2) current REAL state, "
                "(§3) each candidate action's hypothetical outcome from the **world model** (not ALE speculative steps), "
                "(§4) JSON output contract. "
                "When WM §3 disagrees with REAL §2, trust REAL observations for safety and subgoal alignment. "
                'Reply with ONLY JSON, preferably {"subgoal":"...","actions":["ACTION"]}.'
            )
    else:
        sys_m = (
            "You are a short-horizon planner for Montezuma's Revenge. "
            "The USER Markdown includes (§1) REAL trajectory, (§2) current REAL state, "
            "(§3) each candidate action's one-step outcome from the REAL emulator (rolled back), "
            "(§4) JSON output contract. "
            "Infer the active subgoal from current_plan and REAL geometry. "
            "Prefer actions whose REAL one-step preview advances the subgoal; avoid useless repeats. "
            'Reply with ONLY JSON, preferably {"subgoal":"...","actions":["ACTION"]}.'
        )
    if llm_user_prompt_template and str(args.language).lower() == "zh":
        if args.lookahead_mode == "wm":
            if args.wm_backend == "poe":
                sys_m = (
                    "你是 Montezuma's Revenge 的规划模型。§3 为 **PoEWorld 组合 WorldModel（checkpoint）**"
                    "在当前真机物体快照上的候选后果预览；非 exec_py 沙箱 WM。以【2】真机为准。只输出一行 JSON。"
                )
            else:
                sys_m = (
                    "你是 Montezuma's Revenge 的规划模型。§3 为世界模型 WM 上的候选后果预览（未在真机 ALE 上逐步试分支）；"
                    "以【2】真机状态与【1】轨迹为主做安全与子目标判断，WM 仅作参考。只输出一行 JSON，不要 Markdown 围栏。"
                )
        else:
            sys_m = (
                "你是 Montezuma's Revenge 的规划模型。用户消息含完整规则、状态与候选动作一步真实后果；"
                "严格遵守用户消息末尾的输出格式，只输出一行 JSON，不要解释、不要用 Markdown 围栏。"
            )

    last_snap_start: Optional[Dict[str, Any]] = None
    last_reward = 0.0
    last_term_flag = False
    last_trunc_flag = False
    episode_progress_lines: List[str] = []
    full_real_trajectory_so_far: List[Dict[str, Any]] = []
    # save-frames 时默认先走一步 NOOP：ALE/Gymnasium 在 reset() 后直接抓 RGB 常为全零黑屏；
    # 放在 initial_* 之前，以便开局 bundle 与首帧规划看到的画面一致。
    if frames_dir and not bool(args.no_prime_noop_before_save_frames):
        try:
            env.step(noop_action)
            prog.info(
                "save_frames: primed 1× %s before initial snapshot / step_0000_INITIAL.png",
                noop_action,
            )
        except Exception as ex:
            prog.warning("save_frames: prime noop failed: %s", ex)

    initial_real_snapshot = rpe._compact_real_env_state(env)
    initial_player_xy = initial_real_snapshot.get("player_xy")
    initial_all_objects_snap = rpe._real_env_all_objects_snapshot(env)
    key_vanish_success_enabled = bool(
        not args.no_success_on_field_key_vanish and field_level_key_from_objects_snapshot is not None
    )
    saw_field_key_on_objects = False
    if key_vanish_success_enabled:
        fk0 = field_level_key_from_objects_snapshot(initial_all_objects_snap)
        if fk0 is not None:
            saw_field_key_on_objects = True

    if frames_dir:
        reset_png = os.path.join(frames_dir, "step_0000_INITIAL.png")
        if not rpe._save_frame_png(env, reset_png, prog):
            msg = (
                f"[frames] 警告：未能写入首帧 {reset_png}。"
                "见进度日志中含 save_frame 的 WARNING；常见原因：缺 pillow/numpy、取不到 RGB。"
                "若 PNG 仍为全黑，请确认已从 reset 后对 env 渲染过帧；默认已在此处前插一步 NOOP，"
                "否则不要传 --no-prime-noop-before-save-frames。"
            )
            if not args.quiet:
                print(msg, file=sys.stderr, flush=True)
            prog.warning(msg)

    init_bundle_for_subgoal_spec_llm = _bundle_initial_real_for_subgoal_spec(
        initial_real_snapshot, initial_all_objects_snap
    )

    if args.llm_user_prompt_template_path is None:
        chain_template_file = os.path.abspath(default_one_step_prompt_template_path(args.language))
    elif str(args.llm_user_prompt_template_path).strip() == "":
        chain_template_file = os.path.abspath(default_one_step_prompt_template_path(args.language))
    else:
        chain_template_file = os.path.abspath(args.llm_user_prompt_template_path)

    subgoal_chain_text = _read_subgoal_semantic_block_from_plan_template(chain_template_file)
    if len(subgoal_chain_text) < 120:
        subgoal_chain_text = args.llm_current_plan_text
        prog.info("subgoal_semantic_block_short_using_current_plan_text chain_file=%s", chain_template_file)

    subgoal_completion_rubric: Dict[str, Any] = {}
    subgoal_spec_phase0_meta: Dict[str, Any] = {}

    spec_json_arg = (args.subgoal_completion_spec_json or "").strip()
    if spec_json_arg:
        sj = os.path.abspath(spec_json_arg)
        if not os.path.isfile(sj):
            print(f"[error] 找不到 --subgoal-completion-spec-json: {sj}", file=sys.stderr)
            return 2
        with open(sj, "r", encoding="utf-8") as fj:
            subgoal_completion_rubric = json.load(fj)
        if not isinstance(subgoal_completion_rubric, dict):
            print("[error] --subgoal-completion-spec-json 顶层须为 JSON object", file=sys.stderr)
            return 2
        subgoal_spec_phase0_meta = {"mode": "loaded_json", "path": sj}
        prog.info("subgoal_completion_spec loaded from %s", sj)
    elif args.no_subgoal_completion_spec_llm:
        subgoal_completion_rubric = {}
        subgoal_spec_phase0_meta = {"mode": "disabled_flag"}
        prog.info("subgoal_completion_spec_llm skipped (--no-subgoal-completion-spec-llm)")
    else:
        if args.subgoal_spec_prompt_path is None:
            spec_pf = os.path.abspath(default_subgoal_spec_prompt_template_path(args.language))
        elif str(args.subgoal_spec_prompt_path).strip() == "":
            spec_pf = ""
        else:
            spec_pf = os.path.abspath(args.subgoal_spec_prompt_path)

        if spec_pf and os.path.isfile(spec_pf):
            with open(spec_pf, "r", encoding="utf-8") as sf:
                body_tmpl_spec = sf.read()
            subgoal_spec_phase0_meta["prompt_template_path"] = spec_pf
        else:
            if spec_pf:
                prog.warning("subgoal_spec_prompt_path missing=%s — using fallback builtin body", spec_pf)
            _lang_sg = str(args.language).lower()
            if _lang_sg == "en":
                body_tmpl_spec = FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN
                subgoal_spec_phase0_meta["prompt_template_path"] = "FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN"
            else:
                body_tmpl_spec = FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE
                subgoal_spec_phase0_meta["prompt_template_path"] = "FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE"

        _spec_sys = SUBGOAL_SPEC_SYSTEM_EN if str(args.language).lower() == "en" else SUBGOAL_SPEC_SYSTEM_ZH
        subgoal_completion_rubric, raw_spec_out, spec_err = llm_infer_subgoal_completion_spec(
            goal_text=goal_txt,
            subgoal_chain_text=subgoal_chain_text,
            initial_bundle=init_bundle_for_subgoal_spec_llm,
            api_key=api_key,
            llm_model=args.llm_model,
            llm_base_url=args.llm_base_url,
            llm_temperature=args.llm_subgoal_spec_temperature,
            max_tokens=max(2048, int(args.llm_subgoal_spec_max_tokens)),
            prompt_body_template=body_tmpl_spec,
            system_prompt=_spec_sys,
            prog=prog,
        )
        subgoal_spec_phase0_meta.update(
            {
                "mode": "llm_phase0",
                "spec_llm_parse_error": spec_err,
                "spec_llm_raw_head": raw_spec_out[:2400],
            }
        )
        prog.info(
            "subgoal_completion_spec phase0 llm_done err=%s n_sub=%s",
            spec_err,
            len(subgoal_completion_rubric.get("subgoals", []))
            if isinstance(subgoal_completion_rubric.get("subgoals"), list)
            else "n/a",
        )

        if llm_prompt_dir:
            p0_json = os.path.join(llm_prompt_dir, "subgoal_completion_spec_phase0.json")
            with open(p0_json, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "phase0_user_template_path": subgoal_spec_phase0_meta.get("prompt_template_path"),
                        "parsed_spec": subgoal_completion_rubric,
                        "raw_model_text": raw_spec_out,
                        "bundle_sent": init_bundle_for_subgoal_spec_llm,
                    },
                    fh,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            prog.info("wrote phase0 subgoal_completion_spec dump=%s", p0_json)

    awaiting_death_reset = False
    death_count = 0

    geom_completed_max = 0
    checkpoint_hist_len_after_geom: Dict[int, int] = {}
    geom_ckpt_enabled = (
        bool(not args.no_geom_subgoal_checkpoints)
        and advance_geometry_checkpoint is not None
        and build_mindstu_history_from_trajectory_rows is not None
        and build_runner_state is not None
    )
    if not args.no_geom_subgoal_checkpoints and not geom_ckpt_enabled:
        prog.warning("几何 subgoal is_done 检查点不可用（导入 montezuma_subgoal_is_done_registry 失败）；已等价于关闭。")

    checkpoint_after_subgoal: Dict[str, int] = {}
    active_declared_subgoal_tracking: Optional[str] = None
    plan_attempt_counts: Dict[str, int] = {}
    subgoal_recovery_events: List[Dict[str, Any]] = []

    experience_file_path = (args.experience_file or "").strip()
    experience_enabled = bool(experience_file_path)
    experience_traj_anchor_list = [0]
    progress_human_mirror: List[str] = []

    experience_json_path = _experience_sidecar_json_path(experience_file_path) if experience_enabled else ""
    experience_state: Dict[str, Any] = _default_experience_state()

    def persist_experience_artifacts() -> None:
        if not experience_enabled:
            return
        _save_experience_state_json(experience_json_path, experience_state)
        _write_experience_md_mirror(experience_file_path, experience_state, log_dir_note=log_dir)

    if experience_enabled:
        d = os.path.dirname(os.path.abspath(experience_file_path))
        if d:
            os.makedirs(d, exist_ok=True)
        experience_state = _load_experience_state_json(experience_json_path)
        persist_experience_artifacts()

    def merge_experience_transition(old_tr: str, new_sg: str, observation: str) -> None:
        if not experience_enabled:
            return
        io = _subgoal_index_from_id(old_tr)
        ni = _subgoal_index_from_id(new_sg)
        if io is None or ni is None:
            prog.info("experience merge skip transition: non-numeric id %s->%s", old_tr, new_sg)
            return
        tkey = f"{io}_{ni}"
        tr_dict = experience_state.setdefault("transitions", {})
        prev = str(tr_dict.get(tkey, ""))
        merged, err = _experience_merge_via_llm(
            task="transition_merge",
            transition_key=tkey,
            previous_text=prev,
            observation=observation,
            game_axioms_zh=str(experience_state.get("game_axioms_zh", "")),
            api_key=api_key,
            model=args.llm_model,
            base_url=args.llm_base_url,
            temperature=max(0.0, float(args.experience_llm_temperature)),
            max_tokens=max(128, int(args.experience_llm_max_tokens)),
            prog=prog,
        )
        if err or not merged:
            prog.warning("experience transition merge failed key=%s err=%s", tkey, err)
            return
        tr_dict[tkey] = merged[:2000]
        persist_experience_artifacts()

    def merge_experience_death(observation: str) -> None:
        if not experience_enabled:
            return
        prev = str(experience_state.get("death_and_falls_zh", ""))
        merged, err = _experience_merge_via_llm(
            task="death_merge",
            transition_key=None,
            previous_text=prev,
            observation=observation,
            game_axioms_zh=str(experience_state.get("game_axioms_zh", "")),
            api_key=api_key,
            model=args.llm_model,
            base_url=args.llm_base_url,
            temperature=max(0.0, float(args.experience_llm_temperature)),
            max_tokens=max(128, int(args.experience_llm_max_tokens)),
            prog=prog,
        )
        if err or not merged:
            prog.warning("experience death merge failed err=%s", err)
            return
        experience_state["death_and_falls_zh"] = merged[:2000]
        persist_experience_artifacts()

    def merge_experience_recovery(observation: str) -> None:
        if not experience_enabled:
            return
        prev = str(experience_state.get("recovery_zh", ""))
        merged, err = _experience_merge_via_llm(
            task="recovery_merge",
            transition_key=None,
            previous_text=prev,
            observation=observation,
            game_axioms_zh=str(experience_state.get("game_axioms_zh", "")),
            api_key=api_key,
            model=args.llm_model,
            base_url=args.llm_base_url,
            temperature=max(0.0, float(args.experience_llm_temperature)),
            max_tokens=max(128, int(args.experience_llm_max_tokens)),
            prog=prog,
        )
        if err or not merged:
            prog.warning("experience recovery merge failed err=%s", err)
            return
        experience_state["recovery_zh"] = merged[:2000]
        persist_experience_artifacts()

    planning_final_error: Optional[str] = None
    max_iterations = (
        args.max_planning_loop_iterations
        if args.max_planning_loop_iterations > 0
        else int(args.max_real_steps)
    )
    prog.info(
        "planning_outer_loop_cap planner_i_max=%s (from --max-planning-loop-iterations or --max-real-steps) "
        "max_real_steps=%s",
        max_iterations,
        int(args.max_real_steps),
    )

    t = -1
    while True:
        t += 1
        if len(real_history) >= args.max_real_steps:
            break
        if t >= max_iterations:
            planning_final_error = planning_final_error or "max_planning_loop_iterations_hit"
            break

        snap_start = rpe._compact_real_env_state(env)
        all_objects_snap = rpe._real_env_all_objects_snapshot(env)

        last_step_real: Optional[Dict[str, Any]] = None
        if t > 0 and last_snap_start is not None:
            px0 = last_snap_start.get("player_xy")
            px1 = snap_start.get("player_xy")
            last_step_real = {
                "last_executed_action": real_history[-1],
                "last_reward": float(last_reward),
                "last_terminated": bool(last_term_flag),
                "last_truncated": bool(last_trunc_flag),
                "player_xy_immediately_before_that_action": px0,
                "player_xy_now_after_that_action": px1,
                "real_player_position_changed": px0 != px1,
            }

        traj_note: Dict[str, Any] = {}
        real_traj = list(full_real_trajectory_so_far)
        prog_lines = list(episode_progress_lines)
        if args.llm_max_trajectory_steps > 0:
            cap_lines = max(2, args.llm_max_trajectory_steps * 2)
            if len(prog_lines) > cap_lines:
                omitted = len(prog_lines) - cap_lines
                prog_lines = prog_lines[-cap_lines:]
                traj_note["prior_steps_progress_lines_omitted_oldest"] = omitted
            if len(real_traj) > args.llm_max_trajectory_steps:
                omitted = len(real_traj) - args.llm_max_trajectory_steps
                real_traj = real_traj[-args.llm_max_trajectory_steps :]
                traj_note["full_REAL_trajectory_steps_omitted_oldest"] = omitted

        had_queue = bool(llm_plan_queue)
        had_death_wait = bool(awaiting_death_reset)
        should_run_lookahead = (not had_death_wait) and (
            bool(getattr(args, "lookahead_always", False)) or (not had_queue)
        )

        t0_roll = time.perf_counter()
        branch_compact: Dict[str, Any] = {}
        branch_full: Dict[str, Any] = {}
        snapshot_mode = ""
        branch_err = "skipped_queued_action"
        speculative_this_round = 0
        wm_branch_compare_row: Optional[Dict[str, Any]] = None
        if should_run_lookahead:
            if args.lookahead_mode == "wm":
                if args.wm_backend == "poe":
                    assert poe_world_model is not None
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        build_poe_wm_one_step_branch_table(
                            poe_world_model,
                            actions=actions,
                            real_objects_snapshot=all_objects_snap,
                            noop_action=noop_action,
                            fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
                            lives_from_compact=snap_start,
                            det=not bool(args.no_poe_det_world_model),
                            prog=prog,
                        )
                    )
                else:
                    assert wm_ns is not None and init_fn is not None and step_fn is not None
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        _build_wm_one_step_branch_table(
                            init_fn=init_fn,
                            step_fn=step_fn,
                            wm_ns=wm_ns,
                            actions=actions,
                            real_history=real_history,
                            real_objects_snapshot=all_objects_snap,
                            noop_action=noop_action,
                            fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
                            wm_lookahead_source=str(args.wm_lookahead_source),
                            lives_from_compact=snap_start,
                            prog=prog,
                        )
                    )
            else:
                branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                    _build_real_one_step_branch_table(
                        env,
                        actions,
                        prog,
                        noop_action=noop_action,
                        fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
                    )
                )
            total_speculative += speculative_this_round
        roll_dt = time.perf_counter() - t0_roll
        if should_run_lookahead:
            total_speculative_time_s += roll_dt

        if (
            should_run_lookahead
            and args.lookahead_mode == "wm"
            and branch_err == ""
            and branch_compact
        ):
            wm_xy_log: Dict[str, Any] = {}
            for ak, av in branch_compact.items():
                if isinstance(av, dict):
                    if av.get("player_xy") is not None:
                        wm_xy_log[ak] = av.get("player_xy")
                    elif av.get("rollout_error"):
                        wm_xy_log[ak] = {"error": av.get("rollout_error")}
                    else:
                        wm_xy_log[ak] = av
                else:
                    wm_xy_log[ak] = av
            _src_tag = (
                "poe_checkpoint+current_real_objects"
                if args.wm_backend == "poe"
                else str(args.wm_lookahead_source)
            )
            prog.info(
                "wm_lookahead parallel_branch_end_xy planner_i=%s committed=%s source=%s real_player_xy=%s "
                "wm_steps=%s per_action=%s "
                "（各键=从本拍同一 WM 起点独立 rollout 一条候选含宏后的终点；不是先 NOOP 再串其它动作。）",
                t,
                len(real_history),
                _src_tag,
                snap_start.get("player_xy"),
                speculative_this_round,
                json.dumps(wm_xy_log, ensure_ascii=False),
            )

        if (
            bool(getattr(args, "wm_real_branch_compare", False))
            and should_run_lookahead
            and args.lookahead_mode == "wm"
        ):
            if branch_err or not branch_compact:
                wm_real_branch_skips["skipped_wm_branch_error_or_empty"] += 1
                wm_branch_compare_row = {
                    "counted": False,
                    "reason": "wm_branch_error_or_empty",
                    "branch_error": branch_err,
                }
            else:
                real_cmp: Dict[str, Any]
                _real_full_unused: Dict[str, Any]
                real_branch_err: str
                real_spec_steps = 0
                real_cmp, _real_full_unused, _rmode_unused, real_branch_err, real_spec_steps = (
                    _build_real_one_step_branch_table(
                        env,
                        actions,
                        prog,
                        noop_action=noop_action,
                        fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
                    )
                )
                total_speculative += real_spec_steps
                if real_branch_err:
                    wm_real_branch_skips["real_branch_error"] += 1
                    wm_branch_compare_row = {
                        "counted": False,
                        "reason": "real_branch_error",
                        "error": real_branch_err,
                    }
                else:
                    def _br_bump(act_key: str, hit: bool) -> None:
                        b = wm_real_branch_buckets.setdefault(
                            act_key, {"n": 0, "exact_hits": 0}
                        )
                        b["n"] += 1
                        if hit:
                            b["exact_hits"] += 1

                    per_hit: Dict[str, Any] = {}
                    comparable: Dict[str, bool] = {}
                    for act_k in actions:
                        wm_ent = branch_compact.get(act_k)
                        r_ent = real_cmp.get(act_k)
                        skip_wm = isinstance(wm_ent, dict) and wm_ent.get("rollout_error")
                        skip_r = isinstance(r_ent, dict) and r_ent.get("rollout_error")
                        wm_xy = (
                            None
                            if skip_wm
                            else _normalize_player_xy_tuple(
                                wm_ent.get("player_xy") if isinstance(wm_ent, dict) else None  # type: ignore[union-attr]
                            )
                        )
                        re_xy = (
                            None
                            if skip_r
                            else _normalize_player_xy_tuple(
                                r_ent.get("player_xy") if isinstance(r_ent, dict) else None  # type: ignore[union-attr]
                            )
                        )
                        if wm_xy is None or re_xy is None:
                            per_hit[act_k] = {
                                "hit": None,
                                "wm_xy": list(wm_xy) if wm_xy else None,
                                "real_xy": list(re_xy) if re_xy else None,
                                "skip_wm_error": bool(skip_wm),
                                "skip_real_error": bool(skip_r),
                            }
                            continue
                        hit = wm_xy == re_xy
                        comparable[act_k] = bool(hit)
                        per_hit[act_k] = {
                            "hit": bool(hit),
                            "wm_xy": [wm_xy[0], wm_xy[1]],
                            "real_xy": [re_xy[0], re_xy[1]],
                        }
                        _br_bump(act_k, hit)
                        _br_bump("__ALL__", hit)
                    nf = len(actions)
                    if len(comparable) == nf and comparable and all(comparable.values()):
                        wm_real_branch_rounds_all_eight_exact += 1
                    if len(comparable) == nf:
                        wm_real_branch_rounds_full_eight_pairs += 1
                    wm_branch_compare_row = {
                        "counted": True,
                        "pairwise_hits": sum(1 for v in comparable.values() if v),
                        "pairwise_total": len(comparable),
                        "all_actions_exact": bool(
                            len(comparable) == nf and comparable and all(comparable.values())
                        ),
                        "per_action": per_hit,
                        "ale_speculative_steps_this_compare": real_spec_steps,
                    }
                    prog.info(
                        "wm_real_branch_compare planner_i=%s committed=%s pairwise=%s/%s all_eight_exact=%s per_action_hit=%s",
                        t,
                        len(real_history),
                        wm_branch_compare_row["pairwise_hits"],
                        wm_branch_compare_row["pairwise_total"],
                        wm_branch_compare_row["all_actions_exact"],
                        json.dumps({a: comparable.get(a) for a in actions}, ensure_ascii=False),
                    )

        if geom_ckpt_enabled and geom_completed_max <= 0:
            _geom_directive_zh = (
                "几何检查点：`verified_max_subgoal_index`=0（寄存器尚未验证通过任何子目标）。"
                "**输出 JSON 的 `subgoal` 不得抢跑**：在索引未递增前勿写 `subgoal_2` 及更后。"
                "可依画面规划，但序号须与真实几何进度一致；仅凭「感觉」不算完成。"
            )
        elif geom_ckpt_enabled and geom_completed_max >= 8:
            _geom_directive_zh = (
                "几何检查点：已寄存器验证 subgoal_1..subgoal_8；请聚焦夺取钥匙或终局。"
                "未满足终局几何时勿主观宣告通关。"
            )
        elif geom_ckpt_enabled:
            _geom_directive_zh = (
                f"几何检查点：**寄存器已确认完成** subgoal_1..subgoal_{geom_completed_max}（硬性事实）。"
                f"下一轮 **`subgoal` 必须对齐** subgoal_{geom_completed_max + 1}（或与该进度相容的语义），"
                "在寄存器把 subgoal_{geom_completed_max + 1} 验证通过之前，**禁止**把 `subgoal` 写成 "
                f"`subgoal_{geom_completed_max + 2}` 或更后编号——「快完成了」不等于已完成。"
                "若与文字子目标描述矛盾，以本几何进度为准。"
            )
        else:
            _geom_directive_zh = "几何检查点：未启用或模块未载入；仅以启发式与其它字段为准。"

        sg1_done_h, sg1_diag = _montezuma_subgoal1_platform_heuristic(snap_start, branch_compact or {})
        engine_hints: Dict[str, Any] = {
            "montezuma_heuristic_subgoal_1_platform_likely_done": sg1_done_h,
            "montezuma_heuristic_subgoal_1_detail": sg1_diag,
            "declared_tracking_subgoal_id": active_declared_subgoal_tracking,
            "plan_attempt_counts_by_subgoal": dict(plan_attempt_counts),
            "max_plan_attempts_per_subgoal_cfg": args.max_plan_attempts_per_subgoal,
            "subgoal_recovery_cycles_so_far": len(subgoal_recovery_events),
            "hint": (
                "若 heuristic_subgoal_1_platform_likely_done=true，通常应切换到 subgoal_2；"
                "若仍宣称 subgoal_1 则可能少/多步走错（常见多按一次 DOWN 或未到平台却已切目标）。"
            ),
            "geometry_checkpoint_enabled": geom_ckpt_enabled,
            "geom_verified_subgoal_max_index": geom_completed_max,
            "geom_committed_lens_when_verified_by_subgoal_index": dict(checkpoint_hist_len_after_geom),
            "geometry_checkpoint_directive_zh": _geom_directive_zh,
        }

        fc_len_cfg = max(1, int(args.fire_commit_chain_len))
        if not should_run_lookahead:
            if had_death_wait:
                lookahead_note_zh = "本步未运行候选动作分支表（死亡后强制单步/等待恢复）。"
            elif had_queue:
                lookahead_note_zh = (
                    "本步未运行候选动作分支表（上一规划队列仍待执行）。"
                    "可加 --lookahead-always 在队列非空时仍跑 WM/REAL 前瞻。"
                )
            else:
                lookahead_note_zh = "本步未运行候选动作分支表。"
        elif args.lookahead_mode == "wm":
            if args.wm_backend == "poe":
                _poe_intro = (
                    "下列后果为从**当前真机物体列表快照**构造 PoE ObjList 后，"
                    f"在 PoEWorld 组合 WorldModel（checkpoint：`{wm_path_abs}`）上 hypothetical rollout；"
                    "非 exec_py 沙箱，也未在 ALE 上做快照分支。\n"
                )
                if fc_len_cfg > 1:
                    lookahead_note_zh = _poe_intro + (
                        f"- **每个候选**：连续 **{fc_len_cfg}** 步（首帧该键 + **{fc_len_cfg - 1}** × {noop_action}）；"
                        "§3 为序列末尾。\n"
                        f"- 初始化观测键：`{args.poe_obs_dataset_key}`。"
                        "\n提示：Ale 单拍只对 FIRE 族提交多步宏；PoE K 帧为等量 horizon 预览。"
                    )
                else:
                    lookahead_note_zh = _poe_intro + (
                        f"- 初始化合成用观测键：`{args.poe_obs_dataset_key}`。"
                    )
            elif fc_len_cfg > 1:
                lookahead_note_zh = (
                    "下列后果为从当前同步状态起在**世界模型 WM** 上 hypothetical 执行的结果（未写入真机 trajectory；"
                    "统计口径计作 WM step 次数）。\n"
                    f"- **每个候选**：连续 **{fc_len_cfg}** 步——首帧该键，其后 **{fc_len_cfg - 1}** 步固定为 "
                    f"{noop_action}；§3 compact 为**最后一帧**。\n"
                    "**注意：**真机单拍仅以 FIRE 族为多步跳跃宏；本节 LEFT/RIGHT 等为等量 K 帧只读预览。\n"
                    f"- WM 起点：`--wm-lookahead-source={args.wm_lookahead_source}`。"
                )
            else:
                lookahead_note_zh = (
                    "下列每个候选动作为：在 WM 上对当前同步状态做单步 hypothetical step 后的紧凑结果；"
                    f"未写入真机。WM 起点 `--wm-lookahead-source={args.wm_lookahead_source}`。"
                )
        elif fc_len_cfg > 1:
            lookahead_note_zh = (
                "下列后果为从当前帧起在真实仿真器中 hypothetical 执行后的结果（仿真完毕已恢复原状态，未写入真实 trajectory）。\n"
                f"- **每个候选**：**连续 {fc_len_cfg} 步**——首步为该动作 + **{fc_len_cfg - 1}** 步 {noop_action}；§3 compact 末尾帧。\n"
                "**注意：**真机只对 FIRE 族提交宏；本节左/右/上/下为 K 帧后果预览。\n"
            )
        else:
            lookahead_note_zh = (
                "下列每个候选动作为：从当前帧起在真实仿真器上做一步 hypothetical step 后的结果；"
                "仿真后已恢复原状态，尚未在真实 trajectory 上执行。"
            )

        _lookahead_engine_tag = (
            "none_queued_or_death_wait"
            if not should_run_lookahead
            else (
                "poe_wm_branch"
                if args.lookahead_mode == "wm" and args.wm_backend == "poe"
                else ("wm_branch" if args.lookahead_mode == "wm" else "ale_snapshot_branch")
            )
        )

        user_payload: Dict[str, Any] = {
            "goal": goal_txt,
            "current_plan": args.llm_current_plan_text,
            "subgoal_completion_spec": subgoal_completion_rubric,
            "planner_iteration_index": t,
            "real_step_index": t,
            "plan_chunk_steps": max(1, args.llm_plan_chunk_steps),
            "fire_commit_chain_len": fc_len_cfg,
            "lookahead_note": lookahead_note_zh,
            "lookahead_engine": _lookahead_engine_tag,
            "lookahead_snapshot_mode": snapshot_mode if snapshot_mode else None,
            "lookahead_branch_error": branch_err if branch_err and branch_err != "skipped_queued_action" else None,
            "death_count": death_count,
            "awaiting_death_reset": awaiting_death_reset,
            "initial_player_xy": initial_player_xy,
            "geometry_checkpoint": {
                "enabled": geom_ckpt_enabled,
                "verified_max_subgoal_index": geom_completed_max,
                "committed_action_count_when_each_subgoal_verified": dict(
                    checkpoint_hist_len_after_geom
                ),
                "directive_zh": _geom_directive_zh,
            },
            "executed_action_history_length": len(real_history),
            "executed_action_history": list(real_history),
            "history_tail_actions_only": list(real_history[-16:]),
            "queued_actions_from_previous_llm_plan": list(llm_plan_queue),
            "lookahead_always": bool(getattr(args, "lookahead_always", False)),
            "current_llm_subgoal": current_llm_subgoal,
            "current_subgoal_hint": rpe._infer_montezuma_subgoal_hint(snap_start, all_objects_snap),
            "REAL_trajectory_summary": rpe._summarize_real_trajectory_for_prompt(full_real_trajectory_so_far),
            "full_REAL_trajectory_so_far": real_traj,
            "CURRENT_REAL_all_objects": all_objects_snap,
            "REAL_env_compact_at_plan_time": snap_start,
            "allowed_actions_in_order": list(actions),
            "action_semantics": {a: rpe._montezuma_action_semantics().get(a, "") for a in actions},
            "candidate_actions_one_step_REAL_predictions": branch_compact,
            "candidate_actions_one_step_REAL_full_predictions": branch_full,
            "lookahead_predictions_are_wm": args.lookahead_mode == "wm",
            "wm_backend": args.wm_backend if args.lookahead_mode == "wm" else None,
            "poe_obs_dataset_key": (
                args.poe_obs_dataset_key if args.lookahead_mode == "wm" and args.wm_backend == "poe" else None
            ),
            "lookahead_preview_disclaimer_zh_raw": (
                " **注意：【3】中键名 candidate_actions_one_step_REAL_* 沿用 v3 模板；当 lookahead_engine=wm_branch 时其内为 WM 预测，可能与真机不一致；请以【2】真机状态为准。**"
                if args.lookahead_mode == "wm"
                else ""
            ),
            "wm_lookahead_source": args.wm_lookahead_source if args.lookahead_mode == "wm" else None,
            "wm_path": wm_path_abs if args.lookahead_mode == "wm" else None,
            "candidate_actions_one_step_WM_predictions": (
                branch_compact if args.lookahead_mode == "wm" else None
            ),
            "candidate_actions_one_step_WM_full_predictions": (
                branch_full if args.lookahead_mode == "wm" else None
            ),
            "lookahead_wall_time_seconds_last_round": float(roll_dt),
            "lookahead_speculative_env_steps_last_round": speculative_this_round,
            **traj_note,
            "last_step_REAL_env_feedback": last_step_real,
            "engine_hints": engine_hints,
            "accumulated_experience_md": (
                _render_experience_state_for_prompt(
                    experience_state,
                    max_chars=max(4096, int(args.experience_inject_max_chars)),
                )
                if experience_enabled
                else "（未启用 --experience-file。）"
            ),
        }

        user_text, payload_as_sent = _build_llm_user_message_real_lookahead(
            user_payload,
            max_json_chars=max(4096, args.llm_context_max_chars),
            prompt_template=llm_user_prompt_template,
            plan_chunk_steps=max(1, args.llm_plan_chunk_steps),
        )

        raw = ""
        plan_generated_this_step = False
        llm_plan_actions_this_call: List[str] = []
        prompt_paths: Optional[Dict[str, str]] = None
        current_frame_image_path: Optional[str] = None
        waiting_after_death = False
        forced_action_reason: Optional[str] = None
        next_action: Optional[str] = None

        if awaiting_death_reset and rpe._xy_near(snap_start.get("player_xy"), initial_player_xy):
            awaiting_death_reset = False
            current_llm_subgoal = None

        if awaiting_death_reset:
            waiting_after_death = True
            next_action = noop_action
        elif llm_plan_queue:
            next_action = llm_plan_queue.pop(0)
        elif branch_err not in ("", "skipped_queued_action"):
            prog.error("lookahead failed: %s", branch_err)
            step_error = branch_err
            llm_steps.append({"real_step": t, "error": branch_err, "lookahead_predictions": branch_compact})
            break
        else:
            if llm_frame_image_dir:
                frame_path = os.path.join(llm_frame_image_dir, f"step_{t:04d}.png")
                if rpe._save_frame_png(env, frame_path, prog):
                    current_frame_image_path = frame_path

            if llm_prompt_dir:
                prompt_paths = rpe._save_llm_turn_prompt_files(
                    llm_prompt_dir,
                    planner_loop_index=t,
                    system=sys_m,
                    user_message=user_text,
                    context_payload=payload_as_sent,
                    context_before_budget=json.loads(json.dumps(user_payload, ensure_ascii=False, default=str)),
                    model=args.llm_model,
                    temperature=args.llm_temperature,
                    current_frame_image_path=current_frame_image_path,
                )

            try:
                raw = rpe._llm_chat_openai_compatible(
                    system=sys_m,
                    user=user_text,
                    model=args.llm_model,
                    temperature=args.llm_temperature,
                    max_tokens=args.llm_max_tokens,
                    base_url=args.llm_base_url,
                    api_key=api_key,
                    image_path=current_frame_image_path,
                )
            except Exception as ex:
                step_error = f"llm call failed: {ex}"
                prog.error("llm t=%s %s", t, ex)
                llm_steps.append({"real_step": t, "error": step_error})
                break

            parsed_subgoal, parsed_actions = rpe._extract_llm_action_plan(
                raw,
                actions,
                max_actions=max(1, args.llm_plan_chunk_steps),
            )
            if parsed_actions:
                new_sg = _normalize_llm_subgoal_id(parsed_subgoal, raw)
                old_tr = active_declared_subgoal_tracking
                if old_tr is not None and new_sg != old_tr:
                    checkpoint_after_subgoal[old_tr] = len(real_history)
                    if experience_enabled:
                        seg = full_real_trajectory_so_far[experience_traj_anchor_list[0] :]
                        seg_json = json.dumps(seg, ensure_ascii=False, default=str)
                        if len(seg_json) > 12000:
                            seg_json = seg_json[-12000:]
                        plog = "\n".join(progress_human_mirror[-42:])
                        merge_experience_transition(
                            old_tr,
                            new_sg,
                            (
                                f"事件=declared_shift {old_tr}->{new_sg}; planner_t={t}; "
                                f"player_xy_plan≈{snap_start.get('player_xy')}; committed_len={len(real_history)}。\n"
                                f"progress_mirror:\n{plog}\n"
                                f"REAL_traj_segment_json:\n{seg_json}\n"
                                "请将本段压成**单段**更新到该转移键；若先前笔记与坐标事实矛盾请直接改正。"
                            ),
                        )
                        experience_traj_anchor_list[0] = len(full_real_trajectory_so_far)

                active_declared_subgoal_tracking = new_sg
                plan_attempt_counts[new_sg] = plan_attempt_counts.get(new_sg, 0) + 1
                violating_cnt = plan_attempt_counts[new_sg]

                if violating_cnt > max(1, args.max_plan_attempts_per_subgoal):
                    fk = _subgoal_index_from_id(new_sg) or 1
                    replay_actions: List[str] = []
                    if fk > 1:
                        prev_k = fk - 1
                        pk = f"subgoal_{prev_k}"
                        end_idx = checkpoint_after_subgoal.get(pk)
                        if end_idx is None:
                            prog.warning(
                                "recovery_missing_checkpoint_after=%s replay_empty subgoal_recovery",
                                pk,
                            )
                            replay_actions = []
                        else:
                            replay_actions = list(real_history[: int(end_idx)])
                    recover_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    failure_log_path = os.path.join(
                        log_dir, f"subgoal_plan_fail_{new_sg}_{recover_tag}.log"
                    )
                    tail_llm_steps = llm_steps[-40:] if len(llm_steps) > 40 else list(llm_steps)
                    analytic = [
                        f"规划 LLM 在 {args.max_plan_attempts_per_subgoal} 轮内仍将焦点放在 {new_sg}。",
                        f"快照时 player_xy={snap_start.get('player_xy')} heuristic_sg1_platform_done={sg1_done_h} detail={sg1_diag}",
                        "建议：若在平台带(y>=114)且 DOWN 预览 y 不降，应考虑 subgoal_2；常为少走/多做一步 DOWN。",
                    ]
                    replay_summary = {
                        "replay_action_count": len(replay_actions),
                        "replay_tail_actions_preview": replay_actions[-24:] if replay_actions else [],
                        "checkpoint_table": dict(checkpoint_after_subgoal),
                    }
                    _write_subgoal_planning_failure_log(
                        path=failure_log_path,
                        failed_sg=new_sg,
                        attempts_used=violating_cnt,
                        max_attempts=args.max_plan_attempts_per_subgoal,
                        replay_prefix_summary=replay_summary,
                        analytic_lines=analytic,
                        llm_tail=tail_llm_steps,
                    )

                    if len(subgoal_recovery_events) >= max(1, args.max_subgoal_recovery_cycles):
                        planning_final_error = (
                            f"SUBGOAL_PLANNING_EXHAUSTED:{new_sg}:max_recovery_cycles="
                            f"{args.max_subgoal_recovery_cycles}:see {failure_log_path}"
                        )
                        step_error = planning_final_error
                        prog.error(planning_final_error)
                        llm_steps.append(
                            {
                                "real_step": t,
                                "subgoal_recovery_cap": True,
                                "failed_subgoal": new_sg,
                                "failure_log": failure_log_path,
                            }
                        )
                        break

                    prog.warning(
                        "subgoal_recovery subgoal=%s replay_len=%s log=%s",
                        new_sg,
                        len(replay_actions),
                        failure_log_path,
                    )
                    _replay_prefix_in_env(env, replay_actions, level=args.level, seed=args.seed)

                    old_hist = len(real_history)
                    real_history = list(replay_actions)
                    llm_plan_queue.clear()
                    current_llm_subgoal = None
                    active_declared_subgoal_tracking = None
                    plan_attempt_counts.clear()
                    ck_snap_before_recovery_clear = dict(checkpoint_after_subgoal)
                    checkpoint_after_subgoal.clear()
                    last_snap_start = None
                    last_reward = 0.0
                    last_term_flag = False
                    last_trunc_flag = False
                    awaiting_death_reset = False
                    episode_progress_lines.append(
                        f"RECOVERY t={t} failed_focus={new_sg} replay={len(real_history)} log={failure_log_path} "
                        f"(cleared traj prompt tail; abandoned pre-replay hist_len={old_hist})"
                    )
                    full_real_trajectory_so_far.clear()
                    if experience_enabled:
                        experience_traj_anchor_list[0] = 0
                        progress_human_mirror.clear()
                        merge_experience_recovery(
                            json.dumps(
                                {
                                    "explanation_zh": (
                                        "规划 recovery：real_history 截断并重放；replay 静默，progress log 无缺行。"
                                    ),
                                    "recovery_ev": {
                                        "planner_iteration": t,
                                        "failed_subgoal": new_sg,
                                        "plan_llm_attempts_when_triggered": violating_cnt,
                                        "replay_action_count": len(replay_actions),
                                        "failure_log_path": failure_log_path,
                                        "abandoned_history_len": old_hist,
                                    },
                                    "replay_tail_actions": replay_actions[-40:] if replay_actions else [],
                                    "checkpoint_snap": ck_snap_before_recovery_clear,
                                },
                                ensure_ascii=False,
                                indent=2,
                                default=str,
                            )
                        )
                    recovery_ev = {
                        "planner_iteration": t,
                        "failed_subgoal": new_sg,
                        "plan_llm_attempts_when_triggered": violating_cnt,
                        "replay_action_count": len(replay_actions),
                        "failure_log_path": failure_log_path,
                        "recovery_index": len(subgoal_recovery_events) + 1,
                    }
                    subgoal_recovery_events.append(recovery_ev)
                    llm_steps.append(
                        {
                            "real_step": t,
                            "recovery_event": True,
                            "recovery_detail": recovery_ev,
                        }
                    )
                    continue

                llm_plan_id += 1
                current_llm_subgoal = parsed_subgoal
                llm_plan_queue = list(parsed_actions)
                llm_plan_actions_this_call = list(parsed_actions)
                plan_generated_this_step = True
                next_action = llm_plan_queue.pop(0)
            else:
                prog.warning("llm parse fail t=%s raw_head=%s", t, raw[:400])
                if args.single_step_fallback == "noop":
                    next_action = noop_action
                elif args.single_step_fallback == "random":
                    next_action = rng.choice(list(actions))
                else:
                    llm_steps.append({"real_step": t, "fallback": "stop", "llm_raw": raw[:2000]})
                    break

        assert next_action is not None
        forced_action, forced_reason = rpe._forced_action_for_real_state(snap_start, actions)
        if forced_action and next_action != forced_action:
            forced_action_reason = forced_reason
            llm_plan_queue.clear()
            current_llm_subgoal = "下梯子到平台"
            next_action = forced_action

        fc_live = max(1, int(args.fire_commit_chain_len))
        micro_plan_exec = _micro_actions_for_fire_commit(next_action, noop_action, fc_live)

        accumulated_reward_iter = 0.0
        iteration_micro_actions_done: List[str] = []
        micro_step_exc_break = False

        iteration_snap_after: Optional[Dict[str, Any]] = None

        death_event_final = False

        last_mic_reward = 0.0
        last_mic_terminated = False
        last_mic_truncated = False
        lives_here_before_PRIMARY: Any = snap_start.get("lives")
        lives_after_FINAL: Any = snap_start.get("lives")

        replay_snap_fixed = False

        for mic_i, mic_action in enumerate(micro_plan_exec):
            if len(real_history) >= args.max_real_steps:
                break

            snap_before_mic = rpe._compact_real_env_state(env)
            lives_here_before = snap_before_mic.get("lives")
            if mic_i == 0:
                lives_here_before_PRIMARY = lives_here_before

            try:
                _st, reward, terminated, truncated, _info = env.step(mic_action)
            except Exception as ex:
                step_error = f"env.step failed: {ex}"
                llm_steps.append({"real_step": t, "action": mic_action, "error": step_error})
                micro_step_exc_break = True
                break

            real_history.append(mic_action)
            iteration_micro_actions_done.append(mic_action)
            snap_after_real = rpe._compact_real_env_state(env)
            iteration_snap_after = snap_after_real
            lives_here_after = snap_after_real.get("lives")

            accumulated_reward_iter += float(reward)
            last_mic_reward = float(reward)
            last_mic_terminated = bool(terminated)
            last_mic_truncated = bool(truncated)
            lives_after_FINAL = lives_here_after

            _committed = len(real_history)
            _sg_ix = (
                _subgoal_index_from_id(active_declared_subgoal_tracking)
                if active_declared_subgoal_tracking
                else None
            )
            if _sg_ix is not None:
                _sg_prog: Any = _sg_ix
            elif active_declared_subgoal_tracking:
                _sg_prog = active_declared_subgoal_tracking
            elif current_llm_subgoal:
                _sg_prog = current_llm_subgoal
            else:
                _sg_prog = "-"
            prog.info(
                "committed=%s planner_i=%s subgoal=%s action=%s player=%s lives=%s",
                _committed,
                t,
                _sg_prog,
                mic_action,
                snap_after_real.get("player_xy"),
                lives_here_after,
            )
            death_focus_snap = active_declared_subgoal_tracking or current_llm_subgoal
            if experience_enabled:
                progress_human_mirror.append(
                    f"committed={_committed} planner_i={t} subgoal={_sg_prog} action={mic_action} "
                    f"player={snap_after_real.get('player_xy')} lives={lives_here_after}"
                )
                if len(progress_human_mirror) > 240:
                    del progress_human_mirror[:-240]

            is_death_micro = bool(terminated and float(reward) <= 0)
            if isinstance(lives_here_before, int) and isinstance(lives_here_after, int):
                if lives_here_after < lives_here_before:
                    is_death_micro = True

            fr_row = forced_action_reason if mic_i == 0 else None
            full_real_trajectory_so_far.append(
                {
                    "after_step": len(real_history),
                    "planner_loop_index": t,
                    "action": mic_action,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "llm_subgoal": current_llm_subgoal,
                    "forced_action_reason": fr_row,
                    "death": bool(is_death_micro),
                    "lookahead_speculative_env_steps_this_round": speculative_this_round,
                    "REAL_player_xy_before": snap_before_mic.get("player_xy"),
                    "REAL_player_xy_after": snap_after_real.get("player_xy"),
                }
            )

            if geom_ckpt_enabled and not is_death_micro:
                objs_after_geom = rpe._real_env_all_objects_snapshot(env)
                geom_state = build_runner_state(  # type: ignore[misc]
                    compact=snap_after_real,
                    all_objects_snap=objs_after_geom,
                )
                mind_hist_geom = build_mindstu_history_from_trajectory_rows(  # type: ignore[misc]
                    full_real_trajectory_so_far
                )
                while True:
                    new_geom_max, checkpoint_hist_len_after_geom = advance_geometry_checkpoint(  # type: ignore[misc]
                        geom_completed_max=geom_completed_max,
                        checkpoint_hist_len_after=checkpoint_hist_len_after_geom,
                        state=geom_state,
                        mindstu_history=mind_hist_geom,
                        committed_len=len(real_history),
                    )
                    if new_geom_max == geom_completed_max:
                        break
                    geom_completed_max = new_geom_max
                    prog.info(
                        "geom_subgoal_completed verified_sg=%s committed_len=%s checkpoint_hist_lens=%s",
                        geom_completed_max,
                        len(real_history),
                        dict(checkpoint_hist_len_after_geom),
                    )

            episode_progress_lines.append(
                f"subgoal_real planner_i={t} committed={len(real_history)} action={mic_action} "
                f"after={snap_after_real} rew={reward} speculative_table_keys={len(branch_compact)} micro_i={mic_i}"
            )

            total_reward += float(reward)

            if experience_enabled and is_death_micro:
                tail = full_real_trajectory_so_far[-36:]
                tail_txt = json.dumps(tail, ensure_ascii=False, default=str)
                if len(tail_txt) > 14000:
                    tail_txt = tail_txt[-14000:]
                mirror = "\n".join(progress_human_mirror[-48:])
                merge_experience_death(
                    (
                        f"death_event terminated={terminated} reward={reward} "
                        f"lives {lives_here_before}->{lives_here_after}; "
                        f"focus_tracking={death_focus_snap} executed={mic_action}。\n"
                        f"mirror:\n{mirror}\n"
                        f"traj_tail:\n{tail_txt}\n"
                        "请将教训合并进唯一字段：指出与坠落相关的坐标模式和须禁止的动作节律。"
                    )
                )
                experience_traj_anchor_list[0] = len(full_real_trajectory_so_far)

            if is_death_micro:
                death_event_final = True
                death_count += 1
                geom_replay_kept_prefix = 0
                candidate_keep = checkpoint_hist_len_after_geom.get(geom_completed_max, 0) if geom_ckpt_enabled else 0
                if (
                    geom_ckpt_enabled
                    and candidate_keep > 0
                    and candidate_keep <= len(real_history)
                    and not terminated
                ):
                    replay_prefix = real_history[: int(candidate_keep)]
                    hist_before_truncate = len(real_history)
                    try:
                        _replay_prefix_in_env(env, replay_prefix, level=args.level, seed=args.seed)
                        real_history[:] = replay_prefix
                        full_real_trajectory_so_far.clear()
                        episode_progress_lines.clear()
                        experience_traj_anchor_list[0] = 0
                        llm_plan_queue.clear()
                        current_llm_subgoal = None
                        active_declared_subgoal_tracking = None
                        checkpoint_after_subgoal.clear()
                        plan_attempt_counts.clear()
                        awaiting_death_reset = False
                        last_snap_start = rpe._compact_real_env_state(env)
                        replay_snap_fixed = True
                        geom_replay_kept_prefix = int(candidate_keep)
                        episode_progress_lines.append(
                            f"GEOM_DEATH_REPLAY kept_actions={geom_replay_kept_prefix} "
                            f"geom_verified_max_sg={geom_completed_max} dropped_fatal_tail"
                        )
                        prog.warning(
                            "GEOM_DEATH_REPLAY kept_prefix_len=%s geom_verified_sg_max=%s "
                            "(hist_len_before_drop=%s dropped=%s)",
                            geom_replay_kept_prefix,
                            geom_completed_max,
                            hist_before_truncate,
                            max(0, hist_before_truncate - geom_replay_kept_prefix),
                        )
                    except Exception as ex:
                        prog.warning("GEOM_DEATH_REPLAY failed, falling back to normal death wait: %s", ex)
                        geom_replay_kept_prefix = 0

                if geom_replay_kept_prefix == 0:
                    llm_plan_queue.clear()
                    current_llm_subgoal = None
                    active_declared_subgoal_tracking = None
                    checkpoint_after_subgoal.clear()
                    plan_attempt_counts.clear()
                    if not terminated:
                        awaiting_death_reset = True

            if frames_dir:
                rpe._save_frame_png(
                    env,
                    os.path.join(
                        frames_dir,
                        f"step_{len(real_history):04d}_{rpe._safe_frame_token(mic_action)}.png",
                    ),
                    prog,
                )

            if is_death_micro:
                break
            if terminated or truncated:
                break

        if micro_step_exc_break:
            break

        if not replay_snap_fixed:
            last_snap_start = snap_start

        reward = accumulated_reward_iter
        last_reward = float(last_mic_reward)
        last_term_flag = bool(last_mic_terminated)
        last_trunc_flag = bool(last_mic_truncated)
        terminated = bool(last_mic_terminated)
        truncated = bool(last_mic_truncated)
        lives_before = lives_here_before_PRIMARY
        lives_after = lives_after_FINAL
        is_death_event = bool(death_event_final)
        last_term = last_term_flag
        snap_after_real = iteration_snap_after or rpe._compact_real_env_state(env)

        wm_precision_row: Optional[Dict[str, Any]] = None
        if bool(getattr(args, "compared_to_real", False)) and args.lookahead_mode == "wm":
            if not should_run_lookahead:
                wm_next_state_precision_skips["skipped_no_wm_lookahead_round"] += 1
                wm_precision_row = {"counted": False, "reason": "no_wm_lookahead_this_round"}
            elif branch_err:
                wm_next_state_precision_skips["skipped_branch_error"] += 1
                wm_precision_row = {
                    "counted": False,
                    "reason": "lookahead_branch_error",
                    "branch_error": branch_err,
                }
            elif not iteration_micro_actions_done:
                wm_next_state_precision_skips["skipped_no_micro_commit"] += 1
                wm_precision_row = {"counted": False, "reason": "no_micro_commit"}
            elif micro_step_exc_break:
                wm_next_state_precision_skips["skipped_micro_step_exception"] += 1
                wm_precision_row = {"counted": False, "reason": "micro_step_exception_break"}
            else:
                primary = iteration_micro_actions_done[0]
                _fcc = max(1, int(args.fire_commit_chain_len))
                if _fcc > 1 and primary not in ("FIRE", "LEFTFIRE", "RIGHTFIRE"):
                    wm_next_state_precision_skips["skipped_non_fire_k_preview_vs_commit_1_step"] += 1
                    wm_precision_row = {
                        "counted": False,
                        "primary_action": primary,
                        "reason": "wm_branch_preview_k_horizon_real_executes_one_micro_step",
                        "fire_commit_chain_len_cfg": _fcc,
                    }
                else:
                    pred_ent = (
                        branch_compact.get(primary) if isinstance(branch_compact, dict) else None
                    )
                    skip_bad_pred = isinstance(pred_ent, dict) and pred_ent.get("rollout_error")
                    pred_xy = None if skip_bad_pred else _normalize_player_xy_tuple(
                        pred_ent.get("player_xy") if isinstance(pred_ent, dict) else None
                    )
                    act_xy = _normalize_player_xy_tuple(
                        snap_after_real.get("player_xy") if isinstance(snap_after_real, dict) else None
                    )
                    if pred_xy is None or act_xy is None:
                        wm_next_state_precision_skips["skipped_missing_xy_or_wm_error"] += 1
                        wm_precision_row = {
                            "counted": False,
                            "primary_action": primary,
                            "reason": (
                                "wm_rollout_error"
                                if skip_bad_pred
                                else ("missing_coordinates" if act_xy is None else "missing_wm_xy")
                            ),
                            "wm_prediction_entry": pred_ent if isinstance(pred_ent, dict) else None,
                            "real_xy_after_macro": list(act_xy) if act_xy else None,
                        }
                    else:
                        exact_hit = pred_xy == act_xy

                        def _prec_bucket_bump(act_key: str, hit: bool) -> None:
                            b = wm_next_state_precision_buckets.setdefault(
                                act_key, {"n": 0, "exact_hits": 0}
                            )
                            b["n"] += 1
                            if hit:
                                b["exact_hits"] += 1

                        _prec_bucket_bump(primary, exact_hit)
                        _prec_bucket_bump("__ALL__", exact_hit)
                        wm_precision_row = {
                            "counted": True,
                            "primary_action": primary,
                            "wm_predicted_xy": [pred_xy[0], pred_xy[1]],
                            "real_xy_after_macro": [act_xy[0], act_xy[1]],
                            "exact_hit": bool(exact_hit),
                        }
                        prog.info(
                            "wm_vs_real_next_xy planner_i=%s committed=%s action=%s wm_xy=%s real_xy=%s exact_hit=%s",
                            t,
                            len(real_history),
                            primary,
                            wm_precision_row["wm_predicted_xy"],
                            wm_precision_row["real_xy_after_macro"],
                            exact_hit,
                        )

        _llm_step_entry = {
                "planner_iteration": t,
                "committed_env_steps_after_macro": len(real_history),
                "real_step": t,
                "action": iteration_micro_actions_done[0] if iteration_micro_actions_done else next_action,
                "micro_commit_actions": list(iteration_micro_actions_done),
                "fire_commit_chain_len": fc_live,
                "reward": float(reward),
                "llm_subgoal": current_llm_subgoal,
                "plan_generated_this_step": plan_generated_this_step,
                "llm_plan_actions_generated_this_call": llm_plan_actions_this_call,
                "lookahead_predictions_compact": branch_compact,
                "lookahead_predictions_full_meta": {
                    "snapshot_mode": snapshot_mode,
                    "branch_error": branch_err,
                    **(
                        {
                            "wm_lookahead_source": args.wm_lookahead_source,
                            "wm_path": wm_path_abs,
                            "wm_backend": args.wm_backend,
                            **(
                                {
                                    "poe_obs_dataset_key": args.poe_obs_dataset_key,
                                }
                                if args.wm_backend == "poe"
                                else {}
                            ),
                        }
                        if args.lookahead_mode == "wm"
                        else {}
                    ),
                },
                "llm_raw_head": raw[:1500],
                "forced_action_reason": forced_action_reason,
                "waiting_after_death": waiting_after_death,
                "saved_llm_prompt_files": prompt_paths,
                "wm_next_state_prediction_precision_vs_real_round": wm_precision_row,
                "wm_real_branch_compare_vs_ale_snapshot_round": wm_branch_compare_row,
            }

        llm_steps.append(_llm_step_entry)

        if key_vanish_success_enabled and not is_death_event:
            objs_key = rpe._real_env_all_objects_snapshot(env)
            k_now = field_level_key_from_objects_snapshot(objs_key)  # type: ignore[misc]
            if k_now is not None:
                saw_field_key_on_objects = True
            elif saw_field_key_on_objects:
                execution_success = True
                execution_exit_reason = "field_key_vanished_from_objects_snapshot"
                prog.info(
                    "execution_success: %s committed_len=%s action=%s",
                    execution_exit_reason,
                    len(real_history),
                    next_action,
                )
                episode_progress_lines.append(
                    f"FIELD_KEY_VANISH success_exit={execution_exit_reason} committed={len(real_history)}"
                )
                llm_steps[-1]["execution_exit_reason"] = execution_exit_reason
                break

        if last_term_flag and float(last_reward) > 0:
            execution_success = True
            if execution_exit_reason is None:
                execution_exit_reason = "ale_terminated_positive_reward"
                llm_steps[-1]["execution_exit_reason"] = execution_exit_reason
            break
        if last_term_flag and float(last_reward) <= 0:
            death_like = True
            break
        if last_trunc_flag:
            break

        if len(real_history) >= args.max_real_steps:
            break

    if planning_final_error:
        step_error = step_error or planning_final_error

    if args.real_success_mode == "episode_total_reward_positive" and not execution_success and total_reward > 0:
        execution_success = True
        execution_exit_reason = execution_exit_reason or "episode_total_reward_positive_mode"

    wm_prec_summary: Optional[Dict[str, Any]] = None
    if bool(getattr(args, "compared_to_real", False)) and args.lookahead_mode == "wm":
        wm_prec_summary = _finalize_wm_next_state_precision_report(
            wm_next_state_precision_buckets,
            skips=dict(wm_next_state_precision_skips),
            fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
        )

    wm_br_summary: Optional[Dict[str, Any]] = None
    if bool(getattr(args, "wm_real_branch_compare", False)) and args.lookahead_mode == "wm":
        wm_br_summary = _finalize_wm_real_branch_compare_report(
            wm_real_branch_buckets,
            skips=dict(wm_real_branch_skips),
            fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
            rounds_all_eight_exact=wm_real_branch_rounds_all_eight_exact,
            rounds_full_eight_pairs=wm_real_branch_rounds_full_eight_pairs,
        )

    committed = len(real_history)
    summary: Dict[str, Any] = {
        "lookahead_mode": args.lookahead_mode,
        "plan_mode": (
            "llm_subgoal_wm_one_step_branch"
            if args.lookahead_mode == "wm"
            else "llm_subgoal_real_one_step_branch"
        ),
        "game": args.game,
        "level": args.level,
        "seed": args.seed,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "log_dir": log_dir,
        "progress_log": os.path.abspath(progress_log_path),
        "saved_frames_dir": os.path.abspath(frames_dir) if frames_dir else None,
        "saved_llm_prompts_dir": os.path.abspath(llm_prompt_dir) if llm_prompt_dir else None,
        "llm_user_prompt_template_path": template_resolved if llm_user_prompt_template else None,
        "prompt_language": str(args.language).lower(),
        "prompt_assets_directory": prompts_assets_directory(args.language),
        "llm_model": args.llm_model,
        "llm_plan_chunk_steps": args.llm_plan_chunk_steps,
        "fire_commit_chain_len": max(1, int(args.fire_commit_chain_len)),
        "compared_to_real_wm_precision": bool(getattr(args, "compared_to_real", False))
        and (args.lookahead_mode == "wm"),
        "wm_next_state_prediction_precision_vs_real": wm_prec_summary,
        "wm_real_branch_compare_enabled": bool(getattr(args, "wm_real_branch_compare", False))
        and (args.lookahead_mode == "wm"),
        "wm_vs_real_parallel_branch_prediction": wm_br_summary,
        "subgoal_completion_spec_phase0": subgoal_completion_rubric,
        "subgoal_completion_spec_phase0_meta": subgoal_spec_phase0_meta,
        "experience_mirror_md_path": os.path.abspath(experience_file_path) if experience_enabled else None,
        "experience_state_json_path": os.path.abspath(experience_json_path) if experience_enabled else None,
        "experience_mode": ("merged_single_entry_per_transition" if experience_enabled else "off"),
        "real_success_mode": args.real_success_mode,
        "max_real_steps": args.max_real_steps,
        "max_planning_outer_loop_cap": max_iterations,
        "lookahead_always": bool(getattr(args, "lookahead_always", False)),
        "total_committed_env_steps": committed,
        "total_speculative_env_steps": total_speculative,
        "speculative_rollout_wall_time_seconds": round(total_speculative_time_s, 6),
        "max_plan_attempts_per_subgoal": args.max_plan_attempts_per_subgoal,
        "max_subgoal_recovery_cycles": args.max_subgoal_recovery_cycles,
        "subgoal_recovery_events": subgoal_recovery_events,
        "comparison_note": (
            (
                "lookahead_mode=wm：每决策点的 speculative 为在 WM 上消耗的 step() 次数（含 FIRE 宏展开）；"
                "真机 ALE 不执行这些预览步；total_committed_env_steps 仅为真机提交步。"
                + (
                    " 若启用 --wm-real-branch-compare，另计入每拍「整表 ALE 快照 REAL」步数（约为 |A|×FIRE 宏长）。"
                    if bool(getattr(args, "wm_real_branch_compare", False))
                    else ""
                )
            )
            if args.lookahead_mode == "wm"
            else (
                "WM 版 llm_one_step_wm 在同一决策点仅用 WM 走一步×|A| 次近似前向；"
                "本脚本 lookahead_mode=real 时每决策点 speculative≈|A|·(均含 FIRE 族多步宏分摊) 的 ALE 预览（不计入 committed）。"
                "比值 total_speculative / total_committed 可粗略衡量为多付的预览交互。"
            )
        ),
        "death_count": death_count,
        "geom_subgoal_checkpoint_enabled": geom_ckpt_enabled,
        "geom_subgoal_completed_max_verified_index": geom_completed_max,
        "geom_checkpoint_hist_len_after_subgoal_index": dict(checkpoint_hist_len_after_geom),
        "execution_success_count": 1 if execution_success else 0,
        "execution_exit_reason": execution_exit_reason,
        "success_on_field_key_vanish_enabled": key_vanish_success_enabled,
        "results": [
            {
                "plan_id": 0,
                "planning_success": step_error is None,
                "plan_length": committed,
                "actions": list(real_history),
                "execution_success": execution_success,
                "execution_exit_reason": execution_exit_reason,
                "steps_taken": committed,
                "total_reward": total_reward,
                "terminated": last_term,
                "death_like_terminated": death_like,
                "llm_steps": llm_steps,
                "error": step_error,
            }
        ],
    }

    if args.lookahead_mode == "wm":
        summary["wm_path"] = wm_path_abs
        summary["wm_lookahead_source"] = args.wm_lookahead_source
        summary["wm_backend"] = args.wm_backend
        if args.wm_backend == "poe":
            summary["poe_obs_dataset_key"] = args.poe_obs_dataset_key
            summary["poe_det_world_model"] = not bool(args.no_poe_det_world_model)

    if step_error and summary["results"] and summary["results"][0].get("error") is None:
        summary["results"][0]["error"] = step_error

    try:
        env.close()
    except Exception:
        pass

    if wm_prec_summary is not None:
        prog.info("wm_vs_real_next_xy FINAL_SUMMARY=%s", json.dumps(wm_prec_summary, ensure_ascii=False))
        if not args.quiet:
            print(
                "\n[wm_vs_real_next_xy] WM 末端坐标完全命中率汇总（详见 JSON wm_next_state_prediction_precision_vs_real）",
                file=sys.stderr,
            )
            print(json.dumps(wm_prec_summary, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)

    if wm_br_summary is not None:
        prog.info(
            "wm_real_branch_compare FINAL_SUMMARY=%s", json.dumps(wm_br_summary, ensure_ascii=False)
        )
        if not args.quiet:
            print(
                "\n[wm_real_branch_compare] WM 全候选 vs ALE 快照 REAL 逐动作坐标命中率（详见 wm_vs_real_parallel_branch_prediction）",
                file=sys.stderr,
            )
            print(json.dumps(wm_br_summary, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)

    out_path = args.out_json or os.path.join(log_dir, f"subgoal_exec_{ts}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    prog.info("done json=%s", os.path.abspath(out_path))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[ok] JSON: {out_path}", file=sys.stderr)
    print(f"[ok] log_dir: {log_dir}", file=sys.stderr)
    return 0 if not step_error else 1

