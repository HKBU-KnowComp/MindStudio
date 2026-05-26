from __future__ import annotations

import base64
import json
import logging
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple


def _setup_progress_logger(progress_log_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(progress_log_path)) or ".", exist_ok=True)
    lg = logging.getLogger("wm_plan_progress")
    lg.handlers.clear()
    lg.setLevel(logging.INFO)
    fh = logging.FileHandler(progress_log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    lg.addHandler(fh)
    lg.propagate = False
    return lg


def _wm_full_elements(wm_ns: Dict[str, Any], state: Any) -> Any:
    ge = wm_ns.get("get_elements")
    if not callable(ge):
        return _wm_brief_snapshot(wm_ns, state)
    try:
        return ge(state)
    except Exception as e:
        return {"error": str(e)}


def _object_type_key(x: Any) -> str:
    return str(x or "").strip().lower().replace("_", "").replace(" ", "")


def _set_rect_xywh(obj: Any, src: Dict[str, Any]) -> None:
    rect = getattr(obj, "rect", None)
    for attr, key in (("x", "x"), ("y", "y"), ("width", "w"), ("height", "h")):
        if key not in src or src.get(key) is None:
            continue
        val = int(src[key])
        if rect is not None and hasattr(rect, attr):
            setattr(rect, attr, val)
        elif hasattr(obj, attr):
            setattr(obj, attr, val)
    if "x" in src and hasattr(obj, "x"):
        try:
            setattr(obj, "x", int(src["x"]))
        except Exception:
            pass
    if "y" in src and hasattr(obj, "y"):
        try:
            setattr(obj, "y", int(src["y"]))
        except Exception:
            pass


def _build_wm_state_from_real_snapshot(
    init_fn: Any,
    real_objects_snapshot: Optional[Dict[str, Any]],
    wm_ns: Optional[Dict[str, Any]] = None,
) -> Any:
    """Best-effort: initialize WM, then overwrite object xy/wh from current REAL object snapshot."""
    st = init_fn()
    if wm_ns is not None:
        try:
            from mindstudio.subgoal_montezuma.wm_exec_py_compat import (
                inject_real_snapshot_into_list_gamestate,
                is_list_attr_gamestate,
            )

            if is_list_attr_gamestate(st):
                inject_real_snapshot_into_list_gamestate(st, real_objects_snapshot, wm_ns)
                return st
        except Exception:
            pass
    if not isinstance(real_objects_snapshot, dict):
        return st
    raw_objs = real_objects_snapshot.get("objects")
    if not isinstance(raw_objs, list):
        return st

    for row in raw_objs:
        if isinstance(row, dict) and _object_type_key(row.get("type") or row.get("category")) == "player":
            player = getattr(st, "player", None)
            if player is not None:
                _set_rect_xywh(player, row)
            break

    wm_objects = getattr(st, "objects", None)
    if not isinstance(wm_objects, list):
        return st

    by_type: Dict[str, List[Any]] = {}
    for obj in wm_objects:
        typ = _object_type_key(getattr(obj, "type", None) or getattr(obj, "category", None) or obj.__class__.__name__)
        by_type.setdefault(typ, []).append(obj)

    used: Dict[str, int] = {}
    for row in raw_objs:
        if not isinstance(row, dict):
            continue
        typ = _object_type_key(row.get("type") or row.get("category"))
        if typ == "player":
            continue
        idx = used.get(typ, 0)
        candidates = by_type.get(typ) or []
        if idx >= len(candidates):
            continue
        _set_rect_xywh(candidates[idx], row)
        used[typ] = idx + 1
    return st


def _extract_llm_single_action(text: str, valid_actions: List[str]) -> Optional[str]:
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "action" in obj:
            a = str(obj["action"]).upper().strip()
            if a in valid_actions:
                return a
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*?\"action\"[\s\S]*?\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "action" in obj:
                a = str(obj["action"]).upper().strip()
                if a in valid_actions:
                    return a
        except Exception:
            pass
    ja = re.search(r"\[[\s\S]*?\]", s)
    if ja:
        try:
            arr = json.loads(ja.group(0))
            if isinstance(arr, list) and arr:
                a = str(arr[0]).upper().strip()
                if a in valid_actions:
                    return a
        except Exception:
            pass
    esc = [re.escape(x) for x in valid_actions]
    pat = r"\b(" + "|".join(esc) + r")\b"
    found = re.findall(pat, s.upper())
    for x in found:
        if x.upper() in valid_actions:
            return x.upper()
    return None


def _extract_llm_action_plan(text: str, valid_actions: List[str], *, max_actions: int) -> Tuple[Optional[str], List[str]]:
    if not text:
        return None, []
    valid = {a.upper(): a for a in valid_actions}

    def clean_action(x: Any) -> Optional[str]:
        a = str(x).upper().strip()
        return valid.get(a)

    def collect_from_obj(obj: Any) -> Tuple[Optional[str], List[str]]:
        subgoal: Optional[str] = None
        out: List[str] = []
        if isinstance(obj, dict):
            sg = obj.get("subgoal") or obj.get("small_goal") or obj.get("goal")
            if sg is not None:
                subgoal = str(sg)
            arr = obj.get("actions") or obj.get("action_sequence") or obj.get("plan")
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, dict):
                        item = item.get("action")
                    a = clean_action(item)
                    if a:
                        out.append(a)
                        if len(out) >= max(1, max_actions):
                            break
            if not out and "action" in obj:
                a = clean_action(obj.get("action"))
                if a:
                    out.append(a)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    item = item.get("action")
                a = clean_action(item)
                if a:
                    out.append(a)
                    if len(out) >= max(1, max_actions):
                        break
        return subgoal, out

    s = text.strip()
    for candidate in (s, re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE)):
        try:
            subgoal, actions_out = collect_from_obj(json.loads(candidate))
            if actions_out:
                return subgoal, actions_out
        except Exception:
            pass

    m = re.search(r"\{[\s\S]*?\}", s)
    if m:
        try:
            subgoal, actions_out = collect_from_obj(json.loads(m.group(0)))
            if actions_out:
                return subgoal, actions_out
        except Exception:
            pass

    single = _extract_llm_single_action(text, valid_actions)
    return None, [single] if single else []


def _llm_chat_openai_compatible(
    *,
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
    base_url: str,
    api_key: str,
    image_path: Optional[str] = None,
    max_api_retries: int = 8,
    retry_base_seconds: float = 2.0,
) -> str:
    from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=300)
    user_content: Any = user
    if image_path:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        user_content = [
            {"type": "text", "text": user + "\n\n当前帧图像已作为同一条 user message 的 image 输入附加。"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    transient_exc = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
    llm_log = logging.getLogger(__name__)
    last_err: Optional[BaseException] = None
    for attempt in range(max(1, max_api_retries)):
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
                ],
                temperature=temperature,
            )
            return (resp.choices[0].message.content or "").strip()
        except transient_exc as e:
            last_err = e
            if attempt + 1 >= max_api_retries:
                raise
            delay = min(90.0, retry_base_seconds * (2**attempt))
            delay += random.uniform(0.0, min(5.0, 0.25 * delay))
            llm_log.warning(
                "LLM API transient error (%s/%s): %s; retry in %.1fs",
                attempt + 1,
                max_api_retries,
                e,
                delay,
            )
            time.sleep(delay)
    assert last_err is not None
    raise last_err


def _ocatari_ale_from_env(env: Any) -> Optional[Any]:
    """底层 ALE 句柄（与 lookahead_tables.montezuma_ale 同源）。"""
    oc = getattr(env, "_oc", None)
    if oc is None:
        return None
    ale = getattr(oc, "_ale", None)
    if ale is not None:
        return ale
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


def _grab_rgb_from_env(env: Any) -> Optional[Any]:
    """抓屏：OCAtari/ALE 游戏优先 ``ale.getScreenRGB()``，避免 ``render()`` 返回过期 pygame 缓存。"""
    ale = _ocatari_ale_from_env(env)
    if ale is not None:
        try:
            get_rgb2 = getattr(ale, "getScreenRGB2", None)
            get_rgb = getattr(ale, "getScreenRGB", None)
            rgb_out = None
            if callable(get_rgb2):
                rgb_out = get_rgb2()
            if rgb_out is None and callable(get_rgb):
                rgb_out = get_rgb()
            if rgb_out is not None:
                return rgb_out
        except Exception:
            pass
    oc = getattr(env, "_oc", None)
    if oc is not None:
        try:
            if hasattr(oc, "getScreenRGB"):
                return oc.getScreenRGB()
        except Exception:
            pass
    try:
        arr = env.render("rgb_array")  # type: ignore[union-attr]
        if arr is not None:
            return arr
    except Exception:
        pass
    return None


def _save_frame_png(env: Any, path: str, prog: logging.Logger) -> bool:
    try:
        import numpy as np
        from PIL import Image

        frame = _grab_rgb_from_env(env)
        if frame is None:
            prog.warning("save_frame: 无法取得 RGB 帧，跳过 %s", path)
            return False
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[-1] >= 4:
            arr = arr[:, :, :3]
        if arr.ndim == 3 and arr.shape[0] < arr.shape[1]:
            arr = np.transpose(arr, (1, 0, 2))
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        try:
            if arr.size > 0 and arr.ndim == 3 and bool(np.all(arr == 0)):
                prog.warning("save_frame: 像素全为零（常为 reset 后直接抓屏）；路径=%s", path)
        except Exception:
            pass
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        Image.fromarray(arr).save(path)
        return True
    except Exception as ex:
        prog.warning("save_frame: 写入失败 %s — %s", path, ex)
        return False


def _safe_frame_token(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(s))


def _real_env_all_objects_snapshot(env: Any) -> Dict[str, Any]:
    """真机 get_state() 中全部物体及其坐标（与其它字段）。"""
    gs = getattr(env, "get_state", None)
    if not callable(gs):
        return {}
    try:
        st = gs()
    except Exception:
        return {}
    if not isinstance(st, dict):
        return {"state_preview": str(st)[:4000]}
    raw_objs = st.get("objects")
    if not isinstance(raw_objs, list):
        return {"game": st.get("game"), "objects": [], "note": "no objects list on state"}
    cleaned: List[Dict[str, Any]] = []
    for o in raw_objs:
        if not isinstance(o, dict):
            cleaned.append({"repr": str(o)[:240]})
            continue
        row: Dict[str, Any] = {}
        for k in ("type", "category", "x", "y", "w", "h", "rgb", "dx", "dy", "orientation"):
            if k in o and o[k] is not None:
                row[k] = o[k]
        cleaned.append(row)
    snap: Dict[str, Any] = {
        "game": st.get("game"),
        "lives": _real_env_lives(env),
        "num_objects": len(cleaned),
        "objects": cleaned,
    }
    for k in (
        "obstacles_passed_cum",
        "gates_passed_cum",
        "gates_passed_ram",
        "gates_remaining",
        "downhill_speed",
        "downhill_speed_alt",
        "flags_passed_cum",
        "trees_passed_cum",
        "moguls_passed_cum",
        "player_orientation",
        "player_track_x",
        "player_orientation_ram",
        "player_track_x_ram",
        "score",
        "lives",
        "health",
        "lives_ram",
        "restart_fsm",
    ):
        if k in st and st[k] is not None:
            snap[k] = st[k]
    return snap


def _real_env_lives(env: Any) -> Optional[int]:
    oc = getattr(env, "_oc", None)
    candidates = [oc]
    if oc is not None:
        candidates.extend([getattr(oc, "ale", None), getattr(getattr(oc, "unwrapped", None), "ale", None)])
    for obj in candidates:
        if obj is None:
            continue
        lives = getattr(obj, "lives", None)
        if callable(lives):
            try:
                return int(lives())
            except Exception:
                pass
        elif lives is not None:
            try:
                return int(lives)
            except Exception:
                pass
    return None


def _xy_near(a: Any, b: Any, *, tol: int = 4) -> bool:
    if not (isinstance(a, list) and isinstance(b, list) and len(a) >= 2 and len(b) >= 2):
        return False
    try:
        return abs(int(a[0]) - int(b[0])) <= tol and abs(int(a[1]) - int(b[1])) <= tol
    except Exception:
        return False


def _infer_montezuma_subgoal_hint(snap: Dict[str, Any], objects_snap: Dict[str, Any]) -> str:
    player_xy = snap.get("player_xy")
    if not (isinstance(player_xy, list) and len(player_xy) >= 2):
        return "根据 CURRENT_REAL_all_objects 判断当前属于 current_plan 的哪个小目标。"
    try:
        x = int(player_xy[0])
        y = int(player_xy[1])
    except Exception:
        return "根据 CURRENT_REAL_all_objects 判断当前属于 current_plan 的哪个小目标。"

    objs = objects_snap.get("objects") if isinstance(objects_snap, dict) else None
    on_conveyor = False
    if isinstance(objs, list):
        for o in objs:
            if not isinstance(o, dict):
                continue
            typ = str(o.get("type") or "").lower()
            if "convey" not in typ:
                continue
            try:
                ox, oy, ow, oh = int(o.get("x")), int(o.get("y")), int(o.get("w")), int(o.get("h"))
            except Exception:
                continue
            if ox - 8 <= x <= ox + ow + 8 and oy - 24 <= y <= oy + oh + 8:
                on_conveyor = True
                break

    if 68 <= x <= 88 and 73 <= y < 116:
        return "当前仍在中央梯子上，当前小目标必须是继续下梯子到下层平台；在 y >= 116 之前不要切换到抵抗传送带，不要输出 LEFT/RIGHT。"
    if on_conveyor or (54 <= x <= 90 and 116 <= y <= 138):
        return "当前小目标应是抵抗传送带并向右调整位置；优先尝试 RIGHT，避免在传送带上继续 LEFT 或无意义 DOWN。"
    if y >= 150:
        return "玩家可能处于死亡/掉落后的等待区域；若 awaiting_death_reset 为 true，不应生成新 plan。"
    return "根据 current_plan 和当前坐标判断当前小目标；不要重复最近导致死亡或原地不动的动作。"


def _forced_action_for_real_state(snap: Dict[str, Any], actions: List[str]) -> Tuple[Optional[str], Optional[str]]:
    player_xy = snap.get("player_xy")
    if not (isinstance(player_xy, list) and len(player_xy) >= 2):
        return None, None
    try:
        x = int(player_xy[0])
        y = int(player_xy[1])
    except Exception:
        return None, None
    if "DOWN" in actions and 68 <= x <= 88 and 73 <= y < 116:
        return "DOWN", "central_ladder_until_y_116"
    return None, None


def _montezuma_action_semantics() -> Dict[str, str]:
    return {
        "NOOP": "不按方向/跳跃键；用于等待一帧。",
        "LEFT": "向左走/尝试向左移动；在地面或空中通常减少 x。",
        "RIGHT": "向右走/尝试向右移动；在地面或空中通常增加 x。",
        "UP": "在梯子/绳子/可攀爬物上向上爬；不应无条件当成跳跃。",
        "DOWN": "在梯子/绳子/可下爬处向下爬或下移；在中央梯子上下平台时常需要连续 DOWN。",
        "FIRE": "跳跃键；通常表示原地/竖直跳，不是射击。",
        "LEFTFIRE": "向左跳：同时按 LEFT 和 FIRE。",
        "RIGHTFIRE": "向右跳：同时按 RIGHT 和 FIRE。",
    }


def _summarize_real_trajectory_for_prompt(traj: List[Dict[str, Any]], *, tail: int = 40) -> Dict[str, Any]:
    rows = traj[-tail:]
    action_stats: Dict[str, Dict[str, Any]] = {}
    deaths: List[Dict[str, Any]] = []
    no_move_tail: List[Dict[str, Any]] = []
    for r in rows:
        a = str(r.get("action"))
        before = r.get("REAL_player_xy_before")
        after = r.get("REAL_player_xy_after")
        changed = before != after
        st = action_stats.setdefault(a, {"count": 0, "changed_xy": 0, "no_xy_change": 0, "death": 0})
        st["count"] += 1
        if changed:
            st["changed_xy"] += 1
        else:
            st["no_xy_change"] += 1
            no_move_tail.append(
                {
                    "after_step": r.get("after_step"),
                    "action": a,
                    "xy": after,
                    "subgoal": r.get("llm_subgoal"),
                }
            )
        if r.get("death"):
            st["death"] += 1
            deaths.append(
                {
                    "after_step": r.get("after_step"),
                    "action": a,
                    "xy_before": before,
                    "xy_after": after,
                    "lives_remaining": r.get("lives_remaining"),
                    "subgoal": r.get("llm_subgoal"),
                }
            )
    return {
        "tail_window_steps": len(rows),
        "action_stats_in_tail": action_stats,
        "recent_no_move_examples": no_move_tail[-8:],
        "recent_death_events": deaths[-5:],
        "recent_actions_tail": [r.get("action") for r in rows[-16:]],
        "recent_player_xy_tail": [r.get("REAL_player_xy_after") for r in rows[-16:]],
    }


def _format_prompt_template(template: str, p: Dict[str, Any]) -> str:
    """只替换 {field_name} 形式的占位符，避免要求模板里的普通 JSON 大括号转义。"""

    def repl(m: re.Match[str]) -> str:
        key = m.group(1)
        if key.endswith("_raw"):
            return str(p.get(key) or "")
        return json.dumps(p.get(key), ensure_ascii=False, indent=2, default=str)

    return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", repl, template)


def _save_llm_turn_prompt_files(
    out_dir: str,
    *,
    planner_loop_index: int,
    system: str,
    user_message: str,
    context_payload: Dict[str, Any],
    context_before_budget: Dict[str, Any],
    model: str,
    temperature: float,
    current_frame_image_path: Optional[str] = None,
) -> Dict[str, str]:
    """每步调用 API 前写入：JSON（结构化 + 完整字段）与 TXT（便于肉眼查看）。"""
    os.makedirs(out_dir, exist_ok=True)
    base = f"llm_prompt_step_{planner_loop_index:04d}"
    json_path = os.path.join(out_dir, f"{base}.json")
    txt_path = os.path.join(out_dir, f"{base}.txt")
    record: Dict[str, Any] = {
        "planner_loop_index": planner_loop_index,
        "model": model,
        "temperature": temperature,
        "system": system,
        "user_message": user_message,
        "context_json_as_sent_to_model": context_payload,
        "context_json_before_char_budget_trim": context_before_budget,
        "current_frame_image_path": current_frame_image_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=== SYSTEM ===\n")
        f.write(system)
        f.write("\n\n=== USER (exact API user message) ===\n")
        f.write(user_message)
        if current_frame_image_path:
            f.write("\n\n=== ATTACHED IMAGE ===\n")
            f.write(current_frame_image_path)
    return {"json": json_path, "txt": txt_path}


def _compact_real_env_state(env: Any) -> Dict[str, Any]:
    """从 GameEnv.get_state() 抽简要真机状态（供 LLM 看 reward/位置是否变化）。"""
    out: Dict[str, Any] = {}
    gs = getattr(env, "get_state", None)
    if not callable(gs):
        return out
    try:
        st = gs()
    except Exception:
        return out
    if not isinstance(st, dict):
        return {"state_preview": str(st)[:400]}
    objs = st.get("objects") or []
    player_xy: Optional[List[Any]] = None
    if isinstance(objs, list):
        for o in objs[:120]:
            if not isinstance(o, dict):
                continue
            typ = str(o.get("type") or o.get("category") or "").upper()
            if "PLAYER" in typ:
                player_xy = [o.get("x"), o.get("y")]
                break
        out["num_objects"] = len(objs)
    out["player_xy"] = player_xy
    out["lives"] = _real_env_lives(env)
    return out


_WM_METRIC_SCALAR_TYPES: Tuple[type, ...] = (int, float, bool, str)


def _coerce_wm_metrics(el: Any, state: Any) -> Dict[str, Any]:
    """Pull state-level scalars from the WM `get_elements()` dict (preferred) or directly off `state`.

    Only keeps int/float/bool/str values; drops everything else (lists, dicts, pygame rects,
    arbitrary objects). Returns `{}` if nothing usable is found.
    """
    out: Dict[str, Any] = {}
    if isinstance(el, dict):
        m = el.get("metrics")
        if isinstance(m, dict):
            for k, v in m.items():
                if isinstance(v, _WM_METRIC_SCALAR_TYPES) and not isinstance(v, bytes):
                    out[str(k)] = v
    if state is not None:
        for attr in (
            "obstacles_passed_cum",
            "gates_passed_cum",
            "flags_passed_cum",
            "trees_passed_cum",
            "moguls_passed_cum",
            "enemies_destroyed",
            "eggs_destroyed",
            "score",
            "lives",
            "crash_lock",
            "hold_count_left",
            "hold_count_right",
            "player_orientation",
            "player_track_x",
        ):
            if attr in out:
                continue
            try:
                v = getattr(state, attr, None)
            except Exception:
                v = None
            if isinstance(v, _WM_METRIC_SCALAR_TYPES) and not isinstance(v, bytes):
                out[attr] = v
        player_obj = getattr(state, "player", None)
        if player_obj is not None:
            for attr in ("has_key", "on_ladder", "on_rope", "on_conveyor"):
                if attr in out:
                    continue
                try:
                    v = getattr(player_obj, attr, None)
                except Exception:
                    v = None
                if isinstance(v, _WM_METRIC_SCALAR_TYPES) and not isinstance(v, bytes):
                    out[attr] = v
    return out


def _player_xy_from_wm_elements_dict(el: Dict[str, Any]) -> Tuple[Optional[Any], Optional[Any]]:
    """Extract player x/y from get_elements() dict (planner or render-style)."""
    p = el.get("player")
    if isinstance(p, dict):
        x, y = p.get("x"), p.get("y")
        if x is not None or y is not None:
            return x, y
    for item in el.get("elements") or []:
        if not isinstance(item, dict):
            continue
        typ = str(item.get("type") or "").upper()
        if "PLAYER" not in typ or "MISSILE" in typ:
            continue
        if item.get("x") is not None or item.get("y") is not None:
            return item.get("x"), item.get("y")
        rect = item.get("rect")
        if isinstance(rect, dict) and (rect.get("x") is not None or rect.get("y") is not None):
            return rect.get("x"), rect.get("y")
    return None, None


def _player_xy_from_wm_state_obj(state: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Fallback: read player position from GameState attributes (same as single-step eval)."""
    player = getattr(state, "player", None)
    if player is not None:
        rect = getattr(player, "rect", None)
        if rect is not None:
            x = getattr(rect, "x", None)
            y = getattr(rect, "y", None)
            if x is not None or y is not None:
                return x, y
        x = getattr(player, "x", None)
        y = getattr(player, "y", None)
        if x is not None or y is not None:
            return x, y
    plist = getattr(state, "Player", None)
    if isinstance(plist, (list, tuple)) and plist:
        obj = plist[0]
        rect = getattr(obj, "rect", None)
        if rect is not None:
            return getattr(rect, "x", None), getattr(rect, "y", None)
    return None, None


def _wm_brief_snapshot(wm_ns: Dict[str, Any], state: Any) -> Dict[str, Any]:
    """Compact WM snapshot for planning lookahead (player_xy + metrics).

    Prefer get_elements()["player"], but fall back to get_elements_api, render-style
    elements[], or state.player when LLM WMs omit the planner-facing player field.
    """
    el: Optional[Dict[str, Any]] = None
    px: Optional[Any] = None
    py: Optional[Any] = None

    for fn_name in ("get_elements", "get_elements_api"):
        fn = wm_ns.get(fn_name)
        if not callable(fn):
            continue
        try:
            raw = fn(state)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        el = raw
        px, py = _player_xy_from_wm_elements_dict(raw)
        if px is not None or py is not None:
            break

    if px is None and py is None:
        px, py = _player_xy_from_wm_state_obj(state)

    if px is None and py is None:
        try:
            from mindstudio.subgoal_montezuma.wm_exec_py_compat import get_elements_from_list_gamestate

            el = get_elements_from_list_gamestate(state)
            p = el.get("player") or {}
            px, py = p.get("x"), p.get("y")
        except Exception:
            pass

    if px is None and py is None:
        try:
            from mindstudio.agent.evaluation import _extract_objects_from_state

            for o in _extract_objects_from_state(state):
                if str(o.get("type") or "").upper() == "PLAYER":
                    px, py = o.get("x"), o.get("y")
                    break
        except Exception:
            pass

    if px is None and py is None:
        return {}

    metrics_el = el if isinstance(el, dict) else {}
    return {
        "player_x": px,
        "player_y": py,
        "has_key_guess": bool(getattr(getattr(state, "player", None), "has_key", False)),
        "metrics": _coerce_wm_metrics(metrics_el, state),
    }
