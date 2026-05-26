from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
from mindstudio.subgoal_montezuma.constants import (
    DEFAULT_GAME_AXIOMS_ZH,
    EXPERIENCE_MERGE_SYSTEM_ZH,
    EXPERIENCE_STATE_SCHEMA_VERSION,
)
from mindstudio.subgoal_montezuma.json_spec import extract_json_object_any


def default_experience_state() -> Dict[str, Any]:
    return {
        "schema_version": EXPERIENCE_STATE_SCHEMA_VERSION,
        "game_axioms_zh": DEFAULT_GAME_AXIOMS_ZH.strip(),
        "transitions": {},
        "death_and_falls_zh": "",
        "recovery_zh": "",
    }


def experience_sidecar_json_path(primary_path: str) -> str:
    ap = os.path.abspath(primary_path)
    root, ext = os.path.splitext(ap)
    if ext.lower() in (".md", ".markdown"):
        return root + ".experience_state.json"
    return ap + ".experience_state.json"


def load_experience_state_json(json_path: str) -> Dict[str, Any]:
    base = default_experience_state()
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


def save_experience_state_json(json_path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(json_path)) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)


def transition_pair_sort_key(pair_key: str) -> Tuple[int, int]:
    try:
        a, b = pair_key.split("_", 1)
        return int(a), int(b)
    except Exception:
        return 999, 999


def render_experience_state_for_prompt(state: Dict[str, Any], *, max_chars: int) -> str:
    lines: List[str] = []
    lines.append(
        "### 游戏规则与像素理解（可随时在 JSON 中改 game_axioms_zh）\n" + state.get("game_axioms_zh", "").strip()
    )
    tr = state.get("transitions") or {}
    if isinstance(tr, dict) and any(str(v).strip() for v in tr.values()):
        lines.append("\n### 宣称子目标转移要点（每一对仅 **一段**，写坐标/阈值/禁忌）")
        for pk in sorted(tr.keys(), key=transition_pair_sort_key):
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


def write_experience_md_mirror(md_primary_path: str, state: Dict[str, Any], *, log_dir_note: str) -> None:
    """人类可读的镜像；机器以 sidecar JSON 为准。"""
    head = (
        "<!-- AUTO-GENERATED: 请以同目录 *.experience_state.json 为源；勿手改本节后指望自动合并 -->\n"
        f"# 经验快照\n# log_dir={log_dir_note}\n\n"
    )
    body = render_experience_state_for_prompt(state, max_chars=64000)
    with open(md_primary_path, "w", encoding="utf-8") as fh:
        fh.write(head + body + "\n")


def experience_merge_via_llm(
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
    parsed, perr = extract_json_object_any(raw or "")
    if parsed is None:
        prog.warning("experience merge parse failed task=%s p=%s raw_head=%s", task, perr, (raw or "")[:400])
        return "", perr or "parse"
    mz = parsed.get("merged_text_zh")
    if not isinstance(mz, str) or not mz.strip():
        return "", "missing_merged_text_zh"
    return mz.strip(), None
