from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

from .evaluation_singlestep import (
    evaluate_wm_directory_singlestep,
    format_selection_json,
    select_best_candidate_singlestep,
)
from .context_budgets import (
    resolve_entropy_row_budget,
    resolve_refinement_lookahead_prompt_max_steps,
    resolve_wm_experience_json_max_chars,
)
from .refinement import refine_world_model
from .rule_dedup import deduplicate_rules_smart
from .llm import DeepInfraClient, DummyLLMClient, try_parse_json
from .prompt_registry import PromptRegistry
from .schemas import (
    AgentRunConfig,
    DynamicRules,
    State,
    StaticMap,
    Transition,
    WorldModelBranch,
    WorldModelCandidate,
)
from .storage import RunStore


def _now_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


_INFO_KEYS_FOR_WM = (
    "lives",
    "frame_number",
    "t",
    "gates_remaining",
    "gates_passed_ram",
    "downhill_speed",
    "downhill_speed_alt",
    "obstacles_passed_cum",
    "obstacles_passed_delta",
    "score",
    "health",
    "player_x_ram",
    "lives_ram",
    "restart_fsm",
    "gameover_screen",
)


def _compact_step_info(info: Any) -> Dict[str, Any]:
    if not isinstance(info, dict):
        return {}
    out: Dict[str, Any] = {}
    for k in _INFO_KEYS_FOR_WM:
        if k in info and info[k] is not None:
            out[k] = info[k]
    return out


def _extract_scalars_from_state_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    reserved = {"player", "boxes", "targets", "objects", "game"}
    scalars: Dict[str, Any] = {}
    for k, v in data.items():
        if k in reserved or v is None:
            continue
        if isinstance(v, (int, float, str, bool)):
            scalars[k] = v
        elif isinstance(v, dict) and len(v) <= 12:
            scalars[k] = v
    return scalars


def _load_session_transitions(session_json_path: str) -> List[Transition]:
    """
    从 games/<game>/sessions/<level>/last_session.json 读取经验并转成统一 Transition。
    约定：session['steps'] 每条含 action/state/next_state/reward/info 等。
    """
    with open(session_json_path, "r", encoding="utf-8") as f:
        sess = json.load(f)
    steps = sess.get("steps", [])
    transitions: List[Transition] = []

    def _state_from_obj(obj: Any, step_meta: Dict[str, Any]) -> State:
        """
        兼容两类 session：
        1) Sokoban 风格：player/boxes/targets 直接在 step 上
        2) Atari/Montezuma 风格：step.state / step.next_state（含 objects + RAM scalars）
        """
        data = obj if isinstance(obj, dict) else {}
        player = data.get("player")
        boxes = data.get("boxes") or []
        targets = data.get("targets") or []

        elements: Dict[str, Any] = {}
        if "objects" in data:
            elements["objects"] = data.get("objects") or []
        if "game" in data:
            elements["game"] = data.get("game")
        scalars = _extract_scalars_from_state_dict(data)
        if scalars:
            elements["scalars"] = scalars

        return State(
            player=list(player) if isinstance(player, (list, tuple)) else None,
            boxes=[list(b) for b in boxes if isinstance(b, (list, tuple))],
            targets=[list(t) for t in targets if isinstance(t, (list, tuple))],
            elements=elements,
            meta=step_meta,
        )

    def _reward_from_rec(rec: Dict[str, Any]) -> Optional[float]:
        if "reward" not in rec or rec.get("reward") is None:
            return None
        try:
            return float(rec.get("reward"))
        except (TypeError, ValueError):
            return None

    # 新 schema：每条 step 自带 state + next_state
    if steps and isinstance(steps[0], dict) and "state" in steps[0] and "next_state" in steps[0]:
        for i, rec in enumerate(steps):
            if not isinstance(rec, dict):
                continue
            state = _state_from_obj(rec.get("state"), {"t": rec.get("t"), "i": i})
            next_state = _state_from_obj(rec.get("next_state"), {"t": rec.get("t"), "i": i})
            event_val = rec.get("events")
            event_str = str(event_val) if event_val is not None else None
            done_val = rec.get("terminated")
            done = bool(done_val) if done_val is not None else (True if event_str and "win" in event_str.lower() else None)
            info_compact = _compact_step_info(rec.get("info"))
            transitions.append(
                Transition(
                    state=state,
                    action=str(rec.get("action")),
                    next_state=next_state,
                    event=event_str,
                    done=done,
                    reward=_reward_from_rec(rec),
                    source={
                        "i": i,
                        "schema": "step_state_next_state",
                        "info": info_compact,
                    },
                )
            )
        return transitions

    # 旧 schema：用相邻记录构造 transition
    for i in range(len(steps) - 1):
        cur = steps[i]
        nxt = steps[i + 1]
        s = _state_from_obj(cur, {"step": cur.get("step"), "i": i})
        ns = _state_from_obj(nxt, {"step": nxt.get("step"), "i": i + 1})
        event_str = str(nxt.get("events")) if nxt.get("events") is not None else None
        transitions.append(
            Transition(
                state=s,
                action=str(cur.get("action")),
                next_state=ns,
                event=event_str,
                done=True if event_str and "win" in event_str.lower() else None,
                reward=_reward_from_rec(cur),
                source={"i": i, "schema": "adjacent_steps", "info": _compact_step_info(cur.get("info"))},
            )
        )
    return transitions


def _state_from_dict(data: Dict[str, Any]) -> State:
    image = data.get("image")
    return State(
        player=list(data.get("player")) if isinstance(data.get("player"), list) else None,
        boxes=[list(b) for b in (data.get("boxes") or []) if isinstance(b, list)],
        targets=[list(t) for t in (data.get("targets") or []) if isinstance(t, list)],
        elements=dict(data.get("elements") or {}),
        meta=dict(data.get("meta") or {}),
        image=image,
    )


def _transition_from_dict(data: Dict[str, Any]) -> Transition:
    return Transition(
        state=_state_from_dict(data.get("state") or {}),
        action=str(data.get("action")),
        next_state=_state_from_dict(data.get("next_state") or {}),
        event=data.get("event"),
        done=data.get("done"),
        source=dict(data.get("source") or {}),
    )


def _load_transitions_jsonl(path: str) -> List[Transition]:
    transitions: List[Transition] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            transitions.append(_transition_from_dict(json.loads(line)))
    return transitions



class MindStudioAgent:
    """
    Agent 主入口：实现你描述的三个板块 + 评估选择。

    说明：
    - 目前 Sokoban demo 复用已有 sessions 作为“经验采集结果”（否则需要真实环境逐步截图）。
    - 图像索引/比较/命中率等模块留了统一接口，后续你接入新游戏（如 ladder/rope/key）时可直接填实。
    """

    def __init__(self, repo_root: str, prompt_registry: Optional[PromptRegistry] = None):
        self.repo_root = repo_root
        self.prompts = prompt_registry or PromptRegistry.default(repo_root)
        self._prompt_settings_cache: Dict[str, Dict[str, str]] = {}

    # -------- 每游戏 prompt settings 加载 --------
    def _load_game_prompt_settings(self, game_id: str) -> Dict[str, str]:
        """Load games/<game_id>/prompt_settings_en.txt; parse [section] blocks."""
        if game_id in self._prompt_settings_cache:
            return self._prompt_settings_cache[game_id]
        path = os.path.join(self.repo_root, "games", game_id, "prompt_settings_en.txt")
        if not os.path.isfile(path):
            self._prompt_settings_cache[game_id] = {}
            return {}
        sections: Dict[str, str] = {}
        current: Optional[str] = None
        lines: list = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                stripped = line.rstrip("\n")
                if stripped.startswith("[") and stripped.endswith("]") and len(stripped) > 2:
                    if current is not None:
                        sections[current] = "\n".join(lines).strip()
                    current = stripped[1:-1]
                    lines = []
                else:
                    lines.append(stripped)
        if current is not None:
            sections[current] = "\n".join(lines).strip()
        self._prompt_settings_cache[game_id] = sections
        return sections

    def _game_prompt_section(self, cfg, section: str, default: str = "") -> str:
        """Return the content of a section from the game's prompt_settings_en.txt."""
        game_id = str(getattr(cfg, "game", "")).lower()
        settings = self._load_game_prompt_settings(game_id)
        return settings.get(section, default)

    def _game_prompt_kwargs(self, cfg) -> Dict[str, str]:
        """Return all game-specific prompt kwargs for template rendering."""
        return {
            "game_objects_context": self._game_prompt_section(
                cfg, "objects_context",
                "`static_seed` holds initial scene object coordinates"
            ),
            "game_small_steady_motion_hint": self._game_prompt_section(
                cfg, "small_steady_motion_hint", ""
            ),
            "game_rule_categories": self._game_prompt_section(
                cfg, "rule_categories",
                "Induce all observable rules (player movement, collisions, object interactions)."
            ),
            "game_rule_examples": self._game_prompt_section(
                cfg, "rule_examples",
                '[\n  "Rule 1: ...",\n  "Rule 2: ..."\n]'
            ),
            "game_static_attention": self._game_prompt_section(
                cfg, "static_attention",
                "Pay special attention to:\n1) Player initial position\n2) Any moving/interactive objects"
            ),
            "game_static_schema_elements": self._game_prompt_section(
                cfg, "static_schema_elements",
                '    "Player_init": {"x": 0, "y": 0, "w": 0, "h": 0, "rgb": [0,0,0], "context": "..."}'
            ),
            "game_patch_objects": self._game_prompt_section(
                cfg, "patch_objects", "all non-Player game objects"
            ),
            "game_patch_actions": self._game_prompt_section(
                cfg, "patch_actions",
                '"NOOP", "LEFT", "RIGHT", "UP", "DOWN", "FIRE", "LEFTFIRE", "RIGHTFIRE"'
            ),
            "game_refine_special_attention": self._game_prompt_section(
                cfg, "refine_special_attention",
                "   - Player movement and collision correctness\n   - Object position accuracy"
            ),
            "game_refine_object_types": self._game_prompt_section(
                cfg, "refine_object_types", "all non-Player objects"
            ),
            "game_wm_synthesis_guidance": self._game_prompt_section(
                cfg, "wm_synthesis_guidance", ""
            ),
        }

    def _wm_api_patch_block(self, cfg) -> str:
        return self.prompts.render("wm_synthesis_api_patch_v1", **self._game_prompt_kwargs(cfg))

    def _wm_generate_prompt_ids(self, cfg, branch: WorldModelBranch) -> str:
        direct = bool(getattr(cfg, "wm_direct_patch_synthesis", False))
        if branch in (WorldModelBranch.EXP_ONLY, WorldModelBranch.EXP_DIRECT):
            return "generate_wm_exp_direct_v1" if direct else "generate_wm_exp_v1"
        if branch in (WorldModelBranch.ALL, WorldModelBranch.ALL_DIRECT):
            return "generate_wm_all_direct_v1" if direct else "generate_wm_all_v1"
        return "generate_wm_static_rules_v1"

    @staticmethod
    def _wm_branch_for_mode(cfg, kind: str) -> WorldModelBranch:
        direct = bool(getattr(cfg, "wm_direct_patch_synthesis", False))
        if kind == "exp":
            return WorldModelBranch.EXP_DIRECT if direct else WorldModelBranch.EXP_ONLY
        if kind == "all":
            return WorldModelBranch.ALL_DIRECT if direct else WorldModelBranch.ALL
        return WorldModelBranch.STATIC_RULES

    def _bootstrap_from_run(self, store: RunStore, source_run_dir: str) -> None:
        import shutil

        src_data = os.path.join(source_run_dir, "data")
        if not os.path.isdir(src_data):
            raise FileNotFoundError(f"bootstrap source missing data/: {source_run_dir}")
        dst_data = str(store.data_dir)
        os.makedirs(dst_data, exist_ok=True)
        for name in (
            "transitions.jsonl",
            "static.json",
            "rules.json",
            "ready.json",
            "entropy_selected.json",
        ):
            sp = os.path.join(src_data, name)
            if os.path.isfile(sp):
                shutil.copy2(sp, os.path.join(dst_data, name))
        store.log_event("bootstrap_from_run", {"source_run_dir": os.path.abspath(source_run_dir)})

    # -------- 数据压缩/提取（控制 prompt 长度）--------
    @staticmethod
    def _write_prompt_text(store: RunStore, prompt_id: str, rendered: str, tag: str) -> None:
        """
        把调用 LLM 前的完整 prompt 落盘，便于 dry-run 调试。
        """
        out_dir = os.path.join(str(store.data_dir), "prompt_debug")
        os.makedirs(out_dir, exist_ok=True)
        safe_tag = tag.replace(":", "_").replace("/", "_")
        out_path = os.path.join(out_dir, f"{safe_tag}_{prompt_id}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(rendered)

    @staticmethod
    def _read_json_if_exists(path: str) -> Optional[Any]:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _read_text_if_exists(path: str) -> Optional[str]:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def _load_static_map_from_store(self, store: RunStore) -> Optional[StaticMap]:
        payload = self._read_json_if_exists(os.path.join(str(store.data_dir), "static.json"))
        if not isinstance(payload, dict):
            return None
        items = payload.get("items")
        prompt_id = str(payload.get("prompt_id") or "induce_static_v2")
        if not isinstance(items, dict):
            return None
        return StaticMap(items=items, prompt_id=prompt_id, version=self.prompts.get(prompt_id).version)

    def _load_rules_from_store(self, store: RunStore) -> Optional[DynamicRules]:
        payload = self._read_json_if_exists(os.path.join(str(store.data_dir), "rules.json"))
        if not isinstance(payload, dict):
            return None
        rules = payload.get("rules")
        prompt_id = str(payload.get("prompt_id") or "induce_rules_v3")
        if not isinstance(rules, list):
            return None
        return DynamicRules(rules=[str(x) for x in rules], prompt_id=prompt_id, version=self.prompts.get(prompt_id).version)

    def _load_ready_from_store(self, store: RunStore) -> Optional[bool]:
        payload = self._read_json_if_exists(os.path.join(str(store.data_dir), "ready.json"))
        if not isinstance(payload, dict) or "ready" not in payload:
            return None
        return bool(payload.get("ready"))

    def _load_wm_candidate_from_store(self, store: RunStore, branch: WorldModelBranch, patched: bool = False) -> Optional[WorldModelCandidate]:
        suffix = "_patched" if patched else ""
        code = self._read_text_if_exists(os.path.join(str(store.wm_dir), f"{branch.value}{suffix}.py"))
        if code is None:
            return None
        if patched:
            prompt_id = "patch_wm_utils_v1"
        else:
            prompt_id = {
                WorldModelBranch.EXP_ONLY: "generate_wm_exp_v1",
                WorldModelBranch.EXP_DIRECT: "generate_wm_exp_direct_v1",
                WorldModelBranch.STATIC_RULES: "generate_wm_static_rules_v1",
                WorldModelBranch.ALL: "generate_wm_all_v1",
                WorldModelBranch.ALL_DIRECT: "generate_wm_all_direct_v1",
            }[branch]
        return WorldModelCandidate(
            branch=branch,
            code=code,
            prompt_id=prompt_id,
            version=self.prompts.get(prompt_id).version,
        )

    @staticmethod
    def _rule_signature(rule: str) -> str:
        """
        Extract a canonical signature from a rule for semantic dedup.
        Uses (action, entity, effect) triple as fingerprint.
        """
        import re
        text = re.sub(r'^["\']*规则\d*[：:.]?\s*', '', rule.strip())
        text = re.sub(r'^\d+[.、)）]\s*', '', text)
        text = re.sub(r'\*\*', '', text)

        action_map = {
            'LEFTFIRE': 'LEFTFIRE', 'RIGHTFIRE': 'RIGHTFIRE',
            'LEFT': 'LEFT', 'RIGHT': 'RIGHT',
            'UP': 'UP', 'DOWN': 'DOWN',
            'FIRE': 'FIRE', 'NOOP': 'NOOP',
        }
        entity_map = {
            'Player': 'PLAYER', '玩家': 'PLAYER',
            'Skull': 'SKULL', '骷髅': 'SKULL',
            'Platform': 'PLATFORM', '平台': 'PLATFORM',
            'Ladder': 'LADDER', '梯子': 'LADDER',
            'Rope': 'ROPE', '绳子': 'ROPE', '绳索': 'ROPE',
            'Conveyer': 'CONVEYER', '传送带': 'CONVEYER', 'Conveyer_Belt': 'CONVEYER',
            'Barrier': 'BARRIER', '障碍': 'BARRIER', '障碍物': 'BARRIER',
            'Key': 'KEY', '钥匙': 'KEY',
            'Wall': 'WALL', '墙': 'WALL',
        }
        effect_map = {
            '重力': 'GRAVITY', 'gravity': 'GRAVITY',
            '下落': 'FALL', '掉落': 'FALL', '坠落': 'FALL',
            '跳跃': 'JUMP', '跳': 'JUMP',
            '站立': 'STAND', 'standing_on': 'STAND',
            '移动': 'MOVE', '位移': 'MOVE',
            '碰撞': 'COLLIDE', '接触': 'TOUCH', 'touching': 'TOUCH',
            '重叠': 'OVERLAP', 'overlapping': 'OVERLAP',
            '附近': 'NEARBY', 'nearby': 'NEARBY',
            '死亡': 'DEATH', '重置': 'RESET', '复位': 'RESET',
            '水平': 'HORIZ', '垂直': 'VERT',
            '抛物线': 'PARABOLA', '往复': 'PATROL', '巡逻': 'PATROL',
        }

        text_lower = text.lower()
        actions = sorted({v for k, v in action_map.items() if k in text or k.lower() in text_lower})
        entities = sorted({v for k, v in entity_map.items() if k in text or k.lower() in text_lower})
        effects = sorted({v for k, v in effect_map.items() if k in text or k.lower() in text_lower})

        direction = []
        dir_patterns = {
            '向左': 'L', '左移': 'L', '向右': 'R', '右移': 'R',
            '向上': 'U', '上升': 'U', '向下': 'D', '下移': 'D', '下降': 'D',
            '水平': 'H', '垂直': 'V',
        }
        for k, v in dir_patterns.items():
            if k in text:
                direction.append(v)
        direction = sorted(set(direction))

        subject = "PLAYER"
        if any(e in ('SKULL', '骷髅') for e in entities):
            skull_keywords = ['骷髅', 'Skull', 'skull']
            player_keywords = ['玩家', 'Player', 'player']
            first_skull = len(text)
            first_player = len(text)
            for kw in skull_keywords:
                pos = text.find(kw)
                if pos >= 0:
                    first_skull = min(first_skull, pos)
            for kw in player_keywords:
                pos = text.find(kw)
                if pos >= 0:
                    first_player = min(first_player, pos)
            if first_skull < first_player:
                subject = "SKULL"

        sig = f"S:{subject}|A:{','.join(actions)}|E:{','.join(entities)}|D:{','.join(direction)}|F:{','.join(effects)}"
        return sig

    @staticmethod
    def _merge_rules(rules: List[str], new_rules: List[str]) -> List[str]:
        """Merge rules with semantic deduplication based on keyword signatures."""
        from collections import defaultdict

        sig_to_rules: Dict[str, List[str]] = {}
        for rule in rules:
            sig = MindStudioAgent._rule_signature(rule)
            if sig not in sig_to_rules:
                sig_to_rules[sig] = []
            sig_to_rules[sig].append(rule)

        seen_exact = set(rules)

        for rule in new_rules:
            if rule in seen_exact:
                continue
            sig = MindStudioAgent._rule_signature(rule)
            if sig in sig_to_rules:
                existing = sig_to_rules[sig]
                if len(rule) > len(existing[0]):
                    rules[rules.index(existing[0])] = rule
                    existing[0] = rule
                    seen_exact.add(rule)
            else:
                rules.append(rule)
                sig_to_rules[sig] = [rule]
                seen_exact.add(rule)

        return rules

    @staticmethod
    def _is_valid_rule(rule: str) -> bool:
        """Filter out data fragments that aren't actual rules."""
        import re
        text = rule.strip().strip('"').strip()
        if len(text) < 15:
            return False
        if re.match(r'^[\dt=\-:→.、\s\[\]]+$', text):
            return False
        if re.match(r'^\d+\.\s*\*\*\w+', text) and '：' not in text and ':' not in text:
            return False
        if text.startswith('t=') and '规则' not in text and '当' not in text:
            return False
        rule_indicators = ['规则', '当', '如果', '玩家', 'Player', 'Skull', '骷髅',
                          '执行', '动作', '移动', '站立', '碰撞', '下落', '跳跃']
        return any(kw in text for kw in rule_indicators)

    @staticmethod
    def _deduplicate_rules_final(rules: List[str]) -> List[str]:
        """Final pass: filter invalid entries + semantic deduplication."""
        valid_rules = [r for r in rules if MindStudioAgent._is_valid_rule(r)]

        seen_sigs: Dict[str, str] = {}
        result: List[str] = []
        for rule in valid_rules:
            sig = MindStudioAgent._rule_signature(rule)
            if sig not in seen_sigs:
                seen_sigs[sig] = rule
                result.append(rule)
            else:
                if len(rule) > len(seen_sigs[sig]):
                    idx = result.index(seen_sigs[sig])
                    result[idx] = rule
                    seen_sigs[sig] = rule
        return result

    def _restore_rules_progress_from_trace(
        self,
        store: RunStore,
        expected_chunk_starts: List[int],
    ) -> Tuple[List[str], List[int]]:
        if not os.path.exists(store.trace_path):
            return [], []

        chunk_rules: Dict[int, List[str]] = {}
        with open(store.trace_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("kind") != "llm_response":
                    continue
                payload = rec.get("payload") or {}
                if payload.get("prompt_id") != "induce_rules_v3":
                    continue
                chunk_start = payload.get("chunk_start")
                cleaned = payload.get("cleaned")
                if not isinstance(chunk_start, int) or cleaned is None:
                    continue
                parsed = try_parse_json(str(cleaned))
                chunk_rules[chunk_start] = self._rules_from_parsed(parsed if parsed is not None else str(cleaned))

        rules: List[str] = []
        completed: List[int] = []
        for chunk_start in expected_chunk_starts:
            if chunk_start not in chunk_rules:
                break
            completed.append(chunk_start)
            self._merge_rules(rules, chunk_rules[chunk_start])
        return rules, completed

    def _load_rules_progress(
        self,
        store: RunStore,
        expected_chunk_starts: List[int],
        chunk_size: int,
    ) -> Tuple[List[str], List[int]]:
        progress_path = os.path.join(str(store.data_dir), "rules_progress.json")
        payload = self._read_json_if_exists(progress_path)
        if isinstance(payload, dict):
            saved_chunk_size = payload.get("chunk_size")
            saved_starts = payload.get("completed_chunk_starts")
            saved_rules = payload.get("rules")
            if saved_chunk_size == chunk_size and isinstance(saved_starts, list) and isinstance(saved_rules, list):
                completed = [int(x) for x in saved_starts if int(x) in expected_chunk_starts]
                rules = [str(x) for x in saved_rules]
                return rules, completed

        return self._restore_rules_progress_from_trace(store, expected_chunk_starts)

    @staticmethod
    def _extract_objects(state: State) -> List[Dict[str, Any]]:
        elements = state.elements or {}
        objs = elements.get("objects")
        return objs if isinstance(objs, list) else []

    @staticmethod
    def _brief_obj(obj: Dict[str, Any]) -> Dict[str, Any]:
        out = {
            "type": obj.get("type") or obj.get("obj_type"),
            "x": obj.get("x"),
            "y": obj.get("y"),
            "w": obj.get("w"),
            "h": obj.get("h"),
        }
        return out

    def _objects_for_diff(self, state: State) -> List[Dict[str, Any]]:
        """
        返回用于“位置变化比较”的对象列表：
        - 优先使用 Atari/Montezuma 的 elements.objects
        - 否则回退到 Sokoban 的 player/boxes/targets
        """
        objs = self._extract_objects(state)
        if objs:
            return [self._brief_obj(o) for o in objs]

        fallback: List[Dict[str, Any]] = []
        if isinstance(state.player, list) and len(state.player) >= 2:
            fallback.append({"type": "player", "x": int(state.player[0]), "y": int(state.player[1]), "w": None, "h": None})
        for idx, b in enumerate(state.boxes or []):
            if isinstance(b, list) and len(b) >= 2:
                fallback.append({"type": f"box#{idx}", "x": int(b[0]), "y": int(b[1]), "w": None, "h": None})
        for idx, t in enumerate(state.targets or []):
            if isinstance(t, list) and len(t) >= 2:
                fallback.append({"type": f"target#{idx}", "x": int(t[0]), "y": int(t[1]), "w": None, "h": None})
        return fallback

    @staticmethod
    def _group_by_type_sorted(objs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for o in objs:
            tp = str(o.get("type") or "unknown")
            grouped.setdefault(tp, []).append(o)
        for tp, arr in grouped.items():
            grouped[tp] = sorted(
                arr,
                key=lambda x: (
                    int(x.get("x")) if x.get("x") is not None else 10**9,
                    int(x.get("y")) if x.get("y") is not None else 10**9,
                    int(x.get("w")) if x.get("w") is not None else 10**9,
                    int(x.get("h")) if x.get("h") is not None else 10**9,
                ),
            )
        return grouped

    def _typed_objects(self, state: State) -> List[Dict[str, Any]]:
        typed: List[Dict[str, Any]] = []
        grouped = self._group_by_type_sorted(self._objects_for_diff(state))
        for tp in sorted(grouped.keys()):
            for idx, obj in enumerate(grouped[tp]):
                item = dict(obj)
                item["type"] = tp
                item["idx"] = idx
                typed.append(item)
        return typed

    def _changed_objects(self, before: State, after: State) -> List[Dict[str, Any]]:
        """
        输出本步"位置发生变化"的对象（不是只看 player）：
        - moved: 同类型配对后坐标变化
        - appeared/disappeared: 数量不一致导致新增/消失

        对于静态可收集物（如 Egg），改用位置集合做差，避免 OCAtari idx 重排
        产生大量伪 "moved" 记录：只比较 before/after 的位置集合，
        差集中的位置即为真正消失/出现的对象，不输出 idx 字段。
        """
        a = self._group_by_type_sorted(self._objects_for_diff(before))
        b = self._group_by_type_sorted(self._objects_for_diff(after))
        all_types = sorted(set(a.keys()) | set(b.keys()))
        changes: List[Dict[str, Any]] = []

        for tp in all_types:
            arr0 = a.get(tp, [])
            arr1 = b.get(tp, [])

            if tp in self._STATIC_COLLECTIBLE_TYPES:
                # 位置集合做差：真实消失/出现，不产生假 moved，不输出 idx
                pos0 = {(o.get("x"), o.get("y")) for o in arr0}
                pos1 = {(o.get("x"), o.get("y")) for o in arr1}
                for x, y in sorted(pos0 - pos1):
                    changes.append({"type": tp, "change": "disappeared", "pos": [x, y]})
                for x, y in sorted(pos1 - pos0):
                    changes.append({"type": tp, "change": "appeared", "pos": [x, y]})
                continue

            common = min(len(arr0), len(arr1))
            for i in range(common):
                o0, o1 = arr0[i], arr1[i]
                x0, y0 = o0.get("x"), o0.get("y")
                x1, y1 = o1.get("x"), o1.get("y")
                if x0 != x1 or y0 != y1:
                    dx = (int(x1) - int(x0)) if x0 is not None and x1 is not None else None
                    dy = (int(y1) - int(y0)) if y0 is not None and y1 is not None else None
                    changes.append(
                        {
                            "type": tp,
                            "idx": i,
                            "change": "moved",
                            "before": {"x": x0, "y": y0},
                            "after": {"x": x1, "y": y1},
                            "delta": [dx, dy] if dx is not None and dy is not None else None,
                        }
                    )

            for i in range(common, len(arr0)):
                o0 = arr0[i]
                changes.append(
                    {
                        "type": tp,
                        "idx": i,
                        "change": "disappeared",
                        "before": {"x": o0.get("x"), "y": o0.get("y")},
                        "after": None,
                        "delta": None,
                    }
                )
            for i in range(common, len(arr1)):
                o1 = arr1[i]
                changes.append(
                    {
                        "type": tp,
                        "idx": i,
                        "change": "appeared",
                        "before": None,
                        "after": {"x": o1.get("x"), "y": o1.get("y")},
                        "delta": None,
                    }
                )
        return changes
    def _extract_player(self, state: State) -> Tuple[Optional[List[int]], Optional[int]]:
        # 1) 直接字段（Sokoban）
        if isinstance(state.player, list) and len(state.player) >= 2:
            return [int(state.player[0]), int(state.player[1])], None

        # 2) 对象列表（Montezuma）
        for obj in self._extract_objects(state):
            tp = str(obj.get("type", "")).lower()
            if tp == "player":
                x = obj.get("x")
                y = obj.get("y")
                h = obj.get("h")
                if x is not None and y is not None:
                    return [int(x), int(y)], int(h) if h is not None else None
        return None, None

    def _extract_player_box(self, state: State) -> Optional[Dict[str, Any]]:
        for obj in self._typed_objects(state):
            if str(obj.get("type", "")).lower() == "player":
                return obj

        if isinstance(state.player, list) and len(state.player) >= 2:
            return {
                "type": "Player",
                "idx": 0,
                "x": int(state.player[0]),
                "y": int(state.player[1]),
                "w": None,
                "h": None,
            }
        return None

    def _initial_object_lookup(self, transitions: List[Transition]) -> Dict[Tuple[str, int], Dict[str, Any]]:
        if not transitions:
            return {}

        lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for obj in self._typed_objects(transitions[0].state):
            key = (str(obj.get("type") or "unknown"), int(obj.get("idx") or 0))
            lookup[key] = {
                "type": obj.get("type"),
                "x": obj.get("x"),
                "y": obj.get("y"),
                "w": obj.get("w"),
                "h": obj.get("h"),
            }
        return lookup

    def _player_interactions(
        self,
        state: State,
        initial_lookup: Dict[Tuple[str, int], Dict[str, Any]],
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        player = self._extract_player_box(state)
        if player is None or player.get("x") is None or player.get("y") is None:
            return []

        px = int(player["x"])
        py = int(player["y"])
        pw = int(player["w"]) if player.get("w") is not None else 0
        ph = int(player["h"]) if player.get("h") is not None else 0
        p_left, p_top = px, py
        p_right = px + max(1, pw)
        p_bottom = py + max(1, ph)
        p_cx = px + pw / 2.0
        p_cy = py + ph / 2.0

        candidates: List[Tuple[int, float, Dict[str, Any]]] = []
        for obj in self._typed_objects(state):
            if str(obj.get("type", "")).lower() == "player":
                continue
            if obj.get("x") is None or obj.get("y") is None:
                continue

            ox = int(obj["x"])
            oy = int(obj["y"])
            ow = int(obj["w"]) if obj.get("w") is not None else 0
            oh = int(obj["h"]) if obj.get("h") is not None else 0
            o_left, o_top = ox, oy
            o_right = ox + max(1, ow)
            o_bottom = oy + max(1, oh)
            o_cx = ox + ow / 2.0
            o_cy = oy + oh / 2.0

            overlap_x = not (p_right < o_left or o_right < p_left)
            overlap_y = not (p_bottom < o_top or o_bottom < p_top)
            stand_on = overlap_x and abs(p_bottom - o_top) <= 6
            touch_side = overlap_y and (abs(p_left - o_right) <= 4 or abs(p_right - o_left) <= 4)
            distance = abs(p_cx - o_cx) + abs(p_cy - o_cy)

            relation: Optional[str] = None
            rank = 99
            low_type = str(obj.get("type", "")).lower()
            if stand_on:
                relation = "standing_on"
                rank = 0
            elif overlap_x and overlap_y and low_type in {"ladder", "rope"}:
                relation = "overlapping"
                rank = 0
            elif overlap_x and overlap_y:
                relation = "overlapping"
                rank = 1
            elif touch_side:
                relation = "touching"
                rank = 2
            elif distance <= 28:
                relation = "nearby"
                rank = 3

            if relation is None:
                continue

            key = (str(obj.get("type") or "unknown"), int(obj.get("idx") or 0))
            anchor = initial_lookup.get(
                key,
                {
                    "type": obj.get("type"),
                    "x": obj.get("x"),
                    "y": obj.get("y"),
                    "w": obj.get("w"),
                    "h": obj.get("h"),
                },
            )
            candidates.append(
                (
                    rank,
                    distance,
                    {
                        "relation": relation,
                        "object": anchor,
                    },
                )
            )

        candidates.sort(key=lambda item: (item[0], item[1], str(item[2]["object"].get("type"))))
        result: List[Dict[str, Any]] = []
        seen = set()
        for _, _, item in candidates:
            obj = item["object"]
            key = (
                item["relation"],
                obj.get("type"),
                obj.get("x"),
                obj.get("y"),
                obj.get("w"),
                obj.get("h"),
            )
            if key in seen:
                continue
            result.append(item)
            seen.add(key)
            if len(result) >= limit:
                break
        return result

    def _support_label(self, state: State, player_xy: Optional[List[int]], player_h: Optional[int]) -> str:
        """
        给动态规则一个可读上下文标签：玩家“站在/贴近”什么结构上。
        """
        if not player_xy:
            return "unknown"

        px, py = player_xy
        p_bottom = py + (player_h or 0)
        best = None
        best_score = 10**9
        for obj in self._extract_objects(state):
            tp = str(obj.get("type", "")).strip()
            if tp.lower() == "player":
                continue
            x, y = obj.get("x"), obj.get("y")
            w, h = obj.get("w"), obj.get("h")
            if None in (x, y):
                continue
            x0, y0 = int(x), int(y)
            wv, hv = int(w) if w is not None else 0, int(h) if h is not None else 0
            # 优先找“脚下接触/接近”的对象
            overlap_x = (x0 - 2) <= px <= (x0 + max(1, wv) + 2)
            close_y = abs(p_bottom - y0) <= 6
            if overlap_x and close_y:
                return f"{tp}@({x0},{y0})"
            # 其次按距离找最近结构
            dist = abs(px - x0) + abs(p_bottom - y0)
            if dist < best_score:
                best_score = dist
                best = (tp, x0, y0)
        if best is None:
            return "unknown"
        return f"{best[0]}@({best[1]},{best[2]})"

    @staticmethod
    def _scalars_block(state: State) -> Dict[str, Any]:
        elements = state.elements or {}
        sc = elements.get("scalars")
        if isinstance(sc, dict):
            return dict(sc)
        return {}

    @staticmethod
    def _scalar_deltas(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
        deltas: Dict[str, Any] = {}
        for k in set(before.keys()) | set(after.keys()):
            if before.get(k) != after.get(k):
                deltas[k] = {"before": before.get(k), "after": after.get(k)}
        return deltas

    def _build_static_seed(self, transitions: List[Transition]) -> Dict[str, Any]:
        """
        按你的要求：静态信息只取第一条 transition：
        first_state + first_action + first_next_state。
        """
        if not transitions:
            return {}
        t0 = transitions[0]
        s0_player, _ = self._extract_player(t0.state)
        s1_player, _ = self._extract_player(t0.next_state)
        s0_scalars = self._scalars_block(t0.state)
        s1_scalars = self._scalars_block(t0.next_state)
        first_state: Dict[str, Any] = {
            "player": s0_player,
            "objects": [self._brief_obj(o) for o in self._extract_objects(t0.state)],
        }
        first_next_state: Dict[str, Any] = {
            "player": s1_player,
            "objects": [self._brief_obj(o) for o in self._extract_objects(t0.next_state)],
        }
        if s0_scalars:
            first_state["scalars"] = s0_scalars
        if s1_scalars:
            first_next_state["scalars"] = s1_scalars
        return {
            "first_state": first_state,
            "first_action": t0.action,
            "first_next_state": first_next_state,
            "first_reward": t0.reward,
        }

    def _detect_death_reset(
        self, transitions: List[Transition]
    ) -> Tuple[Optional[List[int]], Dict[int, str]]:
        """
        Detect death/reset events by finding frames where player position
        jumps back to (or near) the initial position.
        Returns (initial_pos, {step_index: reason}).
        """
        if not transitions:
            return None, {}

        p0 = None
        for obj in self._extract_objects(transitions[0].state):
            if str(obj.get("type")) == "Player":
                p0 = [int(obj.get("x", 0)), int(obj.get("y", 0))]
                break
        if not p0:
            return None, {}

        death_map: Dict[int, str] = {}
        JUMP_THRESHOLD = 20
        INIT_THRESHOLD = 10

        for i in range(1, len(transitions)):
            prev_next = self._extract_objects(transitions[i - 1].next_state)
            curr_state = self._extract_objects(transitions[i].state)

            p_prev = None
            for o in prev_next:
                if str(o.get("type")) == "Player":
                    p_prev = [int(o.get("x", 0)), int(o.get("y", 0))]
                    break
            p_curr = None
            for o in curr_state:
                if str(o.get("type")) == "Player":
                    p_curr = [int(o.get("x", 0)), int(o.get("y", 0))]
                    break

            if p_prev and p_curr:
                dx = abs(p_curr[0] - p_prev[0])
                dy = abs(p_curr[1] - p_prev[1])
                near_init = abs(p_curr[0] - p0[0]) <= INIT_THRESHOLD and abs(p_curr[1] - p0[1]) <= INIT_THRESHOLD
                if (dx > JUMP_THRESHOLD or dy > JUMP_THRESHOLD) and near_init:
                    death_map[i] = f"death_reset(from=({p_prev[0]},{p_prev[1]}),to=({p_curr[0]},{p_curr[1]}))"

        return p0, death_map

    def _build_dynamic_records(self, transitions: List[Transition]) -> List[Dict[str, Any]]:
        """
        动态规则数据：每步提炼为 action + 本步发生位置变化的对象列表 + 玩家交互对象。
        Death/reset events are annotated so the LLM can distinguish them from normal physics.
        """
        rows: List[Dict[str, Any]] = []
        initial_lookup = self._initial_object_lookup(transitions)
        init_pos, death_map = self._detect_death_reset(transitions)

        for i, t in enumerate(transitions):
            changed = self._changed_objects(t.state, t.next_state)
            sb = self._scalars_block(t.state)
            sa = self._scalars_block(t.next_state)
            scalar_deltas = self._scalar_deltas(sb, sa)

            if init_pos:
                for c in changed:
                    if c.get("type") == "Player" and c.get("change") == "moved":
                        after_xy = c.get("after") or {}
                        ax, ay = after_xy.get("x"), after_xy.get("y")
                        delta = c.get("delta")
                        if ax is not None and ay is not None and delta:
                            near_init = abs(int(ax) - init_pos[0]) <= 10 and abs(int(ay) - init_pos[1]) <= 10
                            big_jump = abs(delta[0]) > 20 or abs(delta[1]) > 20
                            if near_init and big_jump:
                                c["death_reset"] = True

            row: Dict[str, Any] = {
                "t": i,
                "action": t.action,
                "changed_objects": changed,
                "interactions_before": self._player_interactions(t.state, initial_lookup),
                "interactions_after": self._player_interactions(t.next_state, initial_lookup),
                "event": t.event,
            }
            if t.reward is not None:
                row["reward"] = round(float(t.reward), 4)
            if scalar_deltas:
                row["scalar_deltas"] = scalar_deltas
            elif sa:
                row["scalars_after"] = sa
            info = (t.source or {}).get("info")
            if isinstance(info, dict) and info:
                row["info"] = info
            if i in death_map:
                row["death_reset"] = death_map[i]
            rows.append(row)
        return rows

    def _state_to_session_dict(self, state: State) -> Dict[str, Any]:
        """Session 原始形态：player + objects 列表 + scalars（不做按类型合并压缩）。"""
        player, _ = self._extract_player(state)
        out: Dict[str, Any] = {}
        if player is not None:
            out["player"] = player
        objs = self._extract_objects(state)
        if objs:
            out["objects"] = [dict(o) for o in objs]
        scalars = self._scalars_block(state)
        if scalars:
            out["scalars"] = scalars
        return out

    def _build_full_dynamic_records(self, transitions: List[Transition]) -> List[Dict[str, Any]]:
        """完整 state→action→next_state 序列（与 collect session 逐步结构一致，无 changed_objects 压缩）。"""
        rows: List[Dict[str, Any]] = []
        for i, t in enumerate(transitions):
            row: Dict[str, Any] = {
                "t": i,
                "action": t.action,
                "state": self._state_to_session_dict(t.state),
                "next_state": self._state_to_session_dict(t.next_state),
            }
            if t.reward is not None:
                row["reward"] = round(float(t.reward), 4)
            if t.event:
                row["event"] = t.event
            info = (t.source or {}).get("info")
            if isinstance(info, dict) and info:
                row["info"] = info
            rows.append(row)
        return rows

    def _build_experience_records(self, cfg: AgentRunConfig, transitions: List[Transition]) -> List[Dict[str, Any]]:
        fmt = (getattr(cfg, "wm_experience_format", "compact") or "compact").strip().lower()
        if fmt == "full":
            return self._build_full_dynamic_records(transitions)
        return self._build_dynamic_records(transitions)

    def _physics_spec_block(self, cfg: AgentRunConfig, transitions: List[Transition]) -> str:
        """Summarize action→Player delta and scalar deltas from session transitions."""
        if not transitions:
            return ""

        from collections import Counter, defaultdict

        player_deltas: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        scalar_delta_counts: Dict[str, Counter] = defaultdict(Counter)
        reward_by_action: Dict[str, List[float]] = defaultdict(list)

        for t in transitions:
            if t.reward is not None:
                reward_by_action[str(t.action)].append(float(t.reward))

            sb = self._scalars_block(t.state)
            sa = self._scalars_block(t.next_state)
            for k, delta in self._scalar_deltas(sb, sa).items():
                after = delta.get("after")
                if isinstance(after, (int, float, str, bool)):
                    scalar_delta_counts[k][after] += 1

            p0 = p1 = None
            for o in self._extract_objects(t.state):
                if str(o.get("type")) == "Player":
                    p0 = (int(o.get("x", 0)), int(o.get("y", 0)))
                    break
            for o in self._extract_objects(t.next_state):
                if str(o.get("type")) == "Player":
                    p1 = (int(o.get("x", 0)), int(o.get("y", 0)))
                    break
            if p0 and p1:
                player_deltas[str(t.action)].append((p1[0] - p0[0], p1[1] - p0[1]))

        lines = [
            "【Physics / progress statistics from collected session (use to calibrate WM step() and metrics)】",
            f"Game: {cfg.game}",
            "",
        ]

        if player_deltas:
            lines.append("Player (dx, dy) per action — mode over transitions:")
            for action, deltas in sorted(player_deltas.items()):
                mode = Counter(deltas).most_common(1)[0][0]
                lines.append(f"  {action}: mode dx={mode[0]}, dy={mode[1]} (n={len(deltas)})")
            lines.append("")

        if scalar_delta_counts:
            lines.append("Progress scalars — most common value AFTER each action step:")
            for key, counter in sorted(scalar_delta_counts.items()):
                top = counter.most_common(3)
                summary = ", ".join(f"{val}×{cnt}" for val, cnt in top)
                lines.append(f"  {key}: {summary}")
            lines.append("")

        if reward_by_action:
            lines.append("Mean env reward per action:")
            for action, vals in sorted(reward_by_action.items()):
                mean = sum(vals) / max(len(vals), 1)
                lines.append(f"  {action}: mean={mean:.3f} (n={len(vals)})")

        return "\n".join(lines).strip() + "\n"

    def _build_interaction_hints(self, dynamic_rows: List[Dict[str, Any]], limit: int = 40) -> List[str]:
        """
        从动态记录中提炼“元素交互提示”（用于 static 归纳辅助）。
        注意：原始 session 不含显式 interactions 字段，这里是从状态变化近似抽取。
        """
        hints: List[str] = []
        for row in dynamic_rows:
            changed = row.get("changed_objects") or []
            changed_types = []
            for c in changed:
                tp = c.get("type")
                if tp is not None:
                    changed_types.append(str(tp))
            changed_types = sorted(set(changed_types))

            def _fmt_interactions(items: List[Dict[str, Any]]) -> str:
                parts: List[str] = []
                for item in items or []:
                    obj = item.get("object") or {}
                    parts.append(
                        f"{item.get('relation')}:{obj.get('type')}@({obj.get('x')},{obj.get('y')},{obj.get('w')},{obj.get('h')})"
                    )
                return ",".join(parts) if parts else "none"

            before_interactions = row.get("interactions_before") or []
            after_interactions = row.get("interactions_after") or []
            if changed_types or before_interactions != after_interactions:
                hints.append(
                    f"t={row.get('t')} action={row.get('action')} "
                    f"interactions:{_fmt_interactions(before_interactions)}->{_fmt_interactions(after_interactions)} "
                    f"changed:{','.join(changed_types) if changed_types else 'none'}"
                )
            if len(hints) >= limit:
                break
        return hints

    @staticmethod
    def _rules_from_parsed(parsed: Any) -> List[str]:
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
        if isinstance(parsed, dict):
            return [str(v).strip() for v in parsed.values() if str(v).strip()]
        if isinstance(parsed, str):
            return [ln.strip("- ").strip() for ln in parsed.splitlines() if ln.strip()]
        return []

    @staticmethod
    def _row_entropy_score(row: Dict[str, Any]) -> float:
        """
        Score based on how much the state changes between state and next_state.
        More / larger changes = higher score = higher selection priority.
        """
        score = 0.0
        changed = row.get("changed_objects") or []
        before = row.get("interactions_before") or []
        after = row.get("interactions_after") or []

        for c in changed:
            change = c.get("change", "")
            if change in ("appeared", "disappeared"):
                score += 10
            elif change == "moved":
                delta = c.get("delta")
                if isinstance(delta, list) and len(delta) == 2:
                    dx, dy = abs(delta[0] or 0), abs(delta[1] or 0)
                    score += 1 + dx * 0.3 + dy * 0.5
                else:
                    score += 1

        before_rels = {(i.get("relation"), i.get("object", {}).get("type")) for i in before}
        after_rels = {(i.get("relation"), i.get("object", {}).get("type")) for i in after}
        score += len(before_rels.symmetric_difference(after_rels)) * 4

        event = str(row.get("event", ""))
        if event and event not in ("[]", "None", "null", ""):
            score += 5

        return score

    @staticmethod
    def _row_interaction_detail(row: Dict[str, Any]) -> Dict[str, set]:
        """Return {object_type: set_of_relations} from interactions_before/after."""
        detail: Dict[str, set] = {}
        for ia in (row.get("interactions_before") or []) + (row.get("interactions_after") or []):
            tp = ia.get("object", {}).get("type")
            rel = ia.get("relation")
            if tp and rel:
                detail.setdefault(tp, set()).add(rel)
        return detail

    @staticmethod
    def _row_has_close_interaction(row: Dict[str, Any], obj_type: str) -> bool:
        """Check if the row has a close interaction (standing_on, overlapping, touching) with obj_type."""
        close_rels = {"standing_on", "overlapping", "touching"}
        for ia in (row.get("interactions_before") or []) + (row.get("interactions_after") or []):
            if ia.get("object", {}).get("type") == obj_type and ia.get("relation") in close_rels:
                return True
        return False

    def _select_high_entropy_rows(
        self, rows: List[Dict[str, Any]], budget: int
    ) -> List[Dict[str, Any]]:
        """
        Select the most informative rows by entropy score,
        preserving chronological order and ensuring diversity.
        Guarantees representative records for each interaction type,
        specifically seeking records that demonstrate the object's effect.
        """
        if len(rows) <= budget:
            return rows

        MIN_PER_TYPE = 4
        SEGMENT_LEN = 3

        scored = [(i, self._row_entropy_score(row)) for i, row in enumerate(rows)]

        first_n = min(5, len(rows))
        must_keep = set(range(first_n))
        last_n = min(3, len(rows))
        must_keep.update(range(len(rows) - last_n, len(rows)))

        def _player_delta(row: Dict[str, Any]) -> Optional[List[int]]:
            for c in row.get("changed_objects", []) or []:
                if c.get("type") != "Player":
                    continue
                if c.get("death_reset"):
                    return None
                d = c.get("delta")
                if isinstance(d, list) and len(d) == 2:
                    return d
            return None

        def _try_add_index(idx: int, protected: bool = False) -> bool:
            if idx < 0 or idx >= len(rows):
                return False
            # Keep a little headroom for protected interaction evidence before entropy fill.
            if not protected and len(must_keep) >= max(8, budget - 4):
                return False
            if len(must_keep) >= budget:
                return False
            before = len(must_keep)
            must_keep.add(idx)
            return len(must_keep) > before

        def _try_add_segment(start_idx: int, length: int = SEGMENT_LEN) -> int:
            """Add a short chronological segment so the prompt shows action duration effects."""
            added_count = 0
            for j in range(start_idx, min(len(rows), start_idx + length)):
                if _try_add_index(j, protected=True):
                    added_count += 1
            return added_count

        def _segment_is_consistent(start_idx: int, obj_type: str, action: str) -> bool:
            """Prefer short runs with the same action while still interacting with the same object type."""
            end = min(len(rows), start_idx + SEGMENT_LEN)
            if end - start_idx < 2:
                return False
            for j in range(start_idx, end):
                if rows[j].get("action") != action:
                    return False
                if not self._row_has_close_interaction(rows[j], obj_type):
                    return False
                if _player_delta(rows[j]) is None:
                    return False
            return True

        diversity_types = {"Rope", "Conveyer_Belt", "Skull", "Key", "Ladder"}

        for dtype in diversity_types:
            close_rows = [(i, rows[i]) for i in range(len(rows))
                          if self._row_has_close_interaction(rows[i], dtype)]
            if not close_rows:
                continue

            added = 0

            if dtype == "Conveyer_Belt":
                for idx, row in close_rows:
                    if row.get("action") == "NOOP":
                        d = _player_delta(row)
                        if d and abs(d[0]) > 0 and abs(d[0]) <= 5 and abs(d[1]) <= 1:
                            if _segment_is_consistent(idx, dtype, "NOOP"):
                                added += _try_add_segment(idx)
                            elif _try_add_index(idx, protected=True):
                                added += 1
                    if added >= 2:
                        break

            if dtype == "Rope":
                for idx, row in close_rows:
                    if row.get("action") in ("DOWN", "UP"):
                        d = _player_delta(row)
                        if d and abs(d[1]) > 0 and abs(d[1]) <= 10:
                            action = str(row.get("action", ""))
                            if _segment_is_consistent(idx, dtype, action):
                                added += _try_add_segment(idx)
                            elif _try_add_index(idx, protected=True):
                                added += 1
                    if added >= 2:
                        break

            if dtype == "Ladder":
                for idx, row in close_rows:
                    if row.get("action") in ("DOWN", "UP"):
                        d = _player_delta(row)
                        if d and abs(d[1]) > 0 and abs(d[1]) <= 15:
                            action = str(row.get("action", ""))
                            if _segment_is_consistent(idx, dtype, action):
                                added += _try_add_segment(idx)
                            elif _try_add_index(idx, protected=True):
                                added += 1
                    if added >= 2:
                        break

            actions_seen: Dict[str, int] = {}
            for idx, row in close_rows:
                if idx in must_keep:
                    a = row.get("action", "")
                    actions_seen[a] = actions_seen.get(a, 0) + 1

            for idx, row in close_rows:
                if added >= MIN_PER_TYPE:
                    break
                if idx in must_keep:
                    continue
                a = row.get("action", "")
                pc = [c for c in row.get("changed_objects", []) if c.get("type") == "Player"]
                has_death = any(c.get("death_reset") for c in pc)
                if has_death:
                    continue
                if actions_seen.get(a, 0) < 2:
                    if _try_add_index(idx):
                        actions_seen[a] = actions_seen.get(a, 0) + 1
                        added += 1

        remaining = [(i, s) for i, s in scored if i not in must_keep]
        remaining.sort(key=lambda x: -x[1])

        selected_indices = set(must_keep)

        for idx, _ in remaining:
            if len(selected_indices) >= budget:
                break
            too_close = any(abs(idx - si) <= 1 for si in selected_indices)
            if not too_close or (budget - len(selected_indices)) > len(remaining) * 0.5:
                selected_indices.add(idx)

        return [rows[i] for i in sorted(selected_indices)]

    @staticmethod
    def _compact_state_objects(objects: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        将对象列表按类型分组，同类型 w/h 相同时合并为
        {"w": w, "h": h, "xy": [[x,y], ...]} 格式，节省大量 token。
        """
        from collections import defaultdict
        groups: Dict[str, List] = defaultdict(list)
        for obj in objects:
            tp = str(obj.get("type") or "unknown")
            groups[tp].append(obj)

        result: Dict[str, Any] = {}
        for tp, objs in groups.items():
            ws = {o.get("w") for o in objs}
            hs = {o.get("h") for o in objs}
            if len(ws) == 1 and len(hs) == 1:
                w, h = ws.pop(), hs.pop()
                xy = [[o.get("x"), o.get("y")] for o in objs]
                if len(xy) == 1:
                    result[tp] = {"w": w, "h": h, "xy": xy[0]}
                else:
                    result[tp] = {"w": w, "h": h, "xy": xy}
            else:
                result[tp] = [{"x": o.get("x"), "y": o.get("y"), "w": o.get("w"), "h": o.get("h")} for o in objs]
        return result

    # 这些类型的对象是静态可收集物，OCAtari 重排 idx 会产生伪 "moved" 记录，应过滤掉
    _STATIC_COLLECTIBLE_TYPES: ClassVar[frozenset] = frozenset({"Egg"})

    @staticmethod
    def _compact_changed_objects(changed: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        简化 changed_objects：去掉 before 字段（冗余），只保留
        type / idx / change / after / delta / death_reset。

        静态可收集物（如 Egg）的记录来自位置集合做差，格式为
        {"type": "Egg", "change": "disappeared"/"appeared", "pos": [x, y]}，
        直接透传，不做 idx/after/delta 处理。
        """
        out = []
        for c in changed:
            obj_type = c.get("type", "")
            change = c.get("change", "")
            # 静态可收集物（Egg）用 pos 字段，直接透传
            if "pos" in c:
                out.append({"type": obj_type, "change": change, "pos": c["pos"]})
                continue
            entry: Dict[str, Any] = {
                "type": obj_type,
                "idx": c.get("idx"),
                "change": change,
            }
            after = c.get("after")
            if after is not None:
                entry["after"] = [after.get("x"), after.get("y")]
            delta = c.get("delta")
            if delta is not None:
                entry["delta"] = delta
            if c.get("death_reset"):
                entry["death_reset"] = True
            out.append(entry)
        return out
    @staticmethod
    def _compact_dynamic_record(row: Dict[str, Any]) -> Dict[str, Any]:
        """
        压缩单条 dynamic_record：
        - 去掉 interactions_before / interactions_after
        - 去掉全零的 player_velocity_start
        - 简化 changed_objects（去掉 before）
        - 如果无变化也无事件，只保留 t / action
        """
        entry: Dict[str, Any] = {"t": row.get("t"), "action": row.get("action")}

        changed = row.get("changed_objects") or []
        compact_changed = MindStudioAgent._compact_changed_objects(changed)
        if compact_changed:
            entry["changed_objects"] = compact_changed

        if row.get("event"):
            entry["event"] = row["event"]
        if row.get("death_reset"):
            entry["death_reset"] = row["death_reset"]
        if row.get("reward") is not None:
            entry["reward"] = row["reward"]
        sd = row.get("scalar_deltas")
        if isinstance(sd, dict) and sd:
            entry["scalar_deltas"] = sd
        info = row.get("info")
        if isinstance(info, dict) and info:
            entry["info"] = info
        return entry

    def _compact_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        对整个经验 payload 做紧凑化：
        1. first_state/first_next_state 中的 objects 按类型合并坐标
        2. dynamic_records 中去掉 interactions 和冗余字段
        """
        result = dict(payload)

        # 压缩 static_seed
        static = payload.get("static_seed")
        if isinstance(static, dict):
            new_static = dict(static)
            for key in ("first_state", "first_next_state"):
                s = static.get(key)
                if isinstance(s, dict) and "objects" in s:
                    new_s = dict(s)
                    new_s["objects"] = self._compact_state_objects(s["objects"] or [])
                    new_static[key] = new_s
            result["static_seed"] = new_static

        # 压缩 dynamic_records
        rows = payload.get("dynamic_records")
        if isinstance(rows, list):
            result["dynamic_records"] = [self._compact_dynamic_record(r) for r in rows]

        return result

    def _serialize_with_budget(
        self, payload: Dict[str, Any], max_chars: int
    ) -> Tuple[str, int, List[Dict[str, Any]]]:
        """
        把 payload 序列化为 JSON 字符串；若超长，按信息熵筛选 dynamic_records。
        返回：json_text, used_records_count, sampled_rows（实际喂给 LLM 的动态记录）

        max_chars 应由 context_budgets.resolve_wm_experience_json_max_chars(cfg) 提供，
        与模型上下文窗口对齐（见 AgentRunConfig.llm_context_window_tokens 等）。
        """
        payload = self._compact_payload(payload)
        rows = payload.get("dynamic_records")
        if not isinstance(rows, list):
            text = json.dumps(payload, ensure_ascii=False)
            return text, 0, []

        text = json.dumps(payload, ensure_ascii=False)
        if len(text) <= max_chars:
            return text, len(rows), list(rows)

        avg_row_size = len(text) / max(len(rows), 1)
        overhead = len(json.dumps({k: v for k, v in payload.items() if k != "dynamic_records"}, ensure_ascii=False))
        target_rows = max(20, int((max_chars - overhead) / max(avg_row_size, 1)))

        sampled = self._select_high_entropy_rows(rows, target_rows)

        while len(sampled) > 20:
            cur = dict(payload)
            cur["dynamic_records"] = sampled
            text = json.dumps(cur, ensure_ascii=False)
            if len(text) <= max_chars:
                return text, len(sampled), list(sampled)
            sampled = sampled[: int(len(sampled) * 0.8)]

        cur = dict(payload)
        cur["dynamic_records"] = sampled
        text = json.dumps(cur, ensure_ascii=False)
        return text, len(sampled), list(sampled)

    def _serialize_full_with_budget(
        self, payload: Dict[str, Any], max_chars: int
    ) -> Tuple[str, int, List[Dict[str, Any]]]:
        """
        full 经验：不 compact；从 t=0 起取尽可能长的连续前缀，直到 JSON 字符预算。
        """
        rows = payload.get("dynamic_records")
        if not isinstance(rows, list):
            text = json.dumps(payload, ensure_ascii=False)
            return text, 0, []

        if not rows:
            text = json.dumps(payload, ensure_ascii=False)
            return text, 0, []

        overhead = len(
            json.dumps({k: v for k, v in payload.items() if k != "dynamic_records"}, ensure_ascii=False)
        )
        if overhead >= max_chars:
            cur = dict(payload)
            cur["dynamic_records"] = []
            text = json.dumps(cur, ensure_ascii=False)
            return text, 0, []

        lo, hi = 1, len(rows)
        best_n = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            cur = dict(payload)
            cur["dynamic_records"] = rows[:mid]
            if len(json.dumps(cur, ensure_ascii=False)) <= max_chars:
                best_n = mid
                lo = mid + 1
            else:
                hi = mid - 1

        sampled = rows[: max(best_n, 0)]
        cur = dict(payload)
        cur["dynamic_records"] = sampled
        text = json.dumps(cur, ensure_ascii=False)
        return text, len(sampled), list(sampled)

    def _serialize_experience_with_budget(
        self, cfg: AgentRunConfig, payload: Dict[str, Any], max_chars: int
    ) -> Tuple[str, int, List[Dict[str, Any]]]:
        fmt = (getattr(cfg, "wm_experience_format", "compact") or "compact").strip().lower()
        if fmt == "full":
            return self._serialize_full_with_budget(payload, max_chars)
        return self._serialize_with_budget(payload, max_chars)

    def _persist_llm_entropy_selection(
        self,
        store: "RunStore",
        cfg: "AgentRunConfig",
        *,
        session_path: str,
        total_transitions: int,
        wm_experience_json_max_chars: int,
        sampled_rows: List[Dict[str, Any]],
    ) -> None:
        """保存 WM 生成时实际使用的熵选 dynamic_records，供 eval 与 games/datasets 复用。"""
        from .entropy_selection_store import (
            build_entropy_selected_payload,
            game_entropy_selected_path,
            save_entropy_selected,
        )

        if not sampled_rows:
            return

        game_dir = os.path.join(self.repo_root, "games", cfg.game)
        payload = build_entropy_selected_payload(
            game=str(cfg.game),
            level=str(cfg.level),
            session_path=session_path,
            run_id=getattr(cfg, "run_id", None),
            total_transitions=total_transitions,
            wm_experience_json_max_chars=wm_experience_json_max_chars,
            sampled_rows=sampled_rows,
        )
        run_path, game_path = save_entropy_selected(
            payload,
            run_data_dir=str(store.data_dir),
            game_dataset_path=game_entropy_selected_path(game_dir, cfg.level, session_path),
        )
        store.log_event(
            "entropy_selected_saved",
            {
                "selected_count": payload["selected_count"],
                "run_path": run_path,
                "game_dataset_path": game_path,
                "session_path": os.path.abspath(session_path),
            },
        )

    def _game_setting_block(self, cfg: AgentRunConfig) -> str:
        if getattr(cfg, "disable_game_setting", False):
            return ""
        game_setting = self._game_prompt_section(cfg, "game_setting", "")
        block = f"[Game setting and goal]\n{game_setting}\n" if game_setting else ""
        wm_guidance = self._game_prompt_section(cfg, "wm_synthesis_guidance", "")
        if wm_guidance:
            block += (
                "\n[WM synthesis must-follow — these rules override defaults]\n"
                f"{wm_guidance}\n"
            )
        maze_walls = self._game_prompt_section(cfg, "maze_walls", "")
        if maze_walls:
            block += f"\n[Maze walls — pixel-precise wall rectangles (x, y, w, h)]\n{maze_walls}\n"
        return block

    # -------- 收集数据板块 --------
    def collect_experiences(self, store: RunStore, cfg: AgentRunConfig, game_dir: str) -> List[Transition]:
        session_path = getattr(cfg, "session_path", None) or os.path.join(game_dir, "sessions", cfg.level, "last_session.json")
        if not os.path.exists(session_path):
            raise FileNotFoundError(f"未找到会话数据: {session_path}（请先运行游戏采集 sessions）")

        transitions = _load_session_transitions(session_path)
        store.append_transitions(transitions)
        store.log_event(
            "collect_experiences",
            {
                "session_path": session_path,
                "count": len(transitions),
            },
        )
        return transitions

    def induce_static(self, store: RunStore, cfg: AgentRunConfig, llm, transitions: List[Transition]) -> StaticMap:
        prompt_id = "induce_static_v2"
        static_seed = self._build_static_seed(transitions)
        dynamic_rows = self._build_experience_records(cfg, transitions)
        first_transition_raw = transitions[0].to_dict() if transitions else {}
        interaction_hints = self._build_interaction_hints(dynamic_rows, limit=40)
        static_payload = {
            "static_seed": static_seed,
            "transition_sample_line1": first_transition_raw,
            "dynamic_example": dynamic_rows[0] if dynamic_rows else None,
            "interaction_hints": interaction_hints,
            "coordinate_spec": {
                "origin": "top_left",
                "x": "horizontal",
                "y": "vertical",
                "w": "width",
                "h": "height",
                "note": "objects use type/x/y/w/h; optional dx/dy = displacement from previous frame state origin",
            },
        }
        # 归纳前输入（非归纳结果）
        store.write_json("debug_static_seed_input.json", static_seed)
        store.write_json("debug_static_payload_input.json", static_payload)
        rendered = self.prompts.render(
            prompt_id,
            experiences_json=json.dumps(static_payload, ensure_ascii=False),
            game_setting_block=self._game_setting_block(cfg),
            **self._game_prompt_kwargs(cfg),
        )
        self._write_prompt_text(store, prompt_id, rendered, "00_induce_static")
        store.log_event("prompt", {"prompt_id": prompt_id, "rendered": rendered[:4000]})
        resp = llm.call_json(rendered)
        store.log_event("llm_response", {"prompt_id": prompt_id, "cleaned": resp.cleaned_text[:4000]})

        items = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
        static_map = StaticMap(items=items, prompt_id=prompt_id, version=self.prompts.get(prompt_id).version)
        store.write_json("static.json", {"items": items, "prompt_id": prompt_id})
        return static_map

    def induce_rules(self, store: RunStore, cfg: AgentRunConfig, llm, transitions: List[Transition]) -> DynamicRules:
        prompt_id = "induce_rules_v3"
        static_seed = self._build_static_seed(transitions)
        dynamic_rows = self._build_experience_records(cfg, transitions)
        store.write_json("debug_rules_static_seed_input.json", static_seed)
        store.write_json("debug_dynamic_records_input.json", dynamic_rows)

        payload = {
            "static_seed": static_seed,
            "dynamic_records": dynamic_rows,
        }
        wm_cap = resolve_wm_experience_json_max_chars(cfg)
        exp_json, used_rows, _rules_sampled = self._serialize_experience_with_budget(cfg, payload, max_chars=wm_cap)
        store.write_json("debug_rules_payload.json", json.loads(exp_json))
        store.log_event("rules_input", {
            "wm_experience_json_max_chars": wm_cap,
            "wm_experience_format": getattr(cfg, "wm_experience_format", "compact"),
            "total_rows": len(dynamic_rows),
            "used_rows": used_rows if used_rows else len(dynamic_rows),
        })

        rendered = self.prompts.render(
            prompt_id,
            experiences_json=exp_json,
            game_setting_block=self._game_setting_block(cfg),
            **self._game_prompt_kwargs(cfg),
        )
        self._write_prompt_text(store, prompt_id, rendered, "01_induce_rules")
        store.log_event("prompt", {"prompt_id": prompt_id, "rendered": rendered[:4000]})

        resp = llm.call_json(rendered)
        store.log_event("llm_response", {"prompt_id": prompt_id, "cleaned": resp.cleaned_text[:4000]})

        rules = self._rules_from_parsed(resp.parsed_json if resp.parsed_json is not None else resp.cleaned_text)

        rules_count_before = len(rules)
        valid_rules = [r for r in rules if self._is_valid_rule(r)]
        rules = deduplicate_rules_smart(
            valid_rules,
            llm=llm if not cfg.dry_run else None,
            similarity_threshold=0.85,
            keyword_dedup_fn=self._deduplicate_rules_final,
        )
        store.log_event("rules_dedup", {
            "before_dedup": rules_count_before,
            "after_filter": len(valid_rules),
            "after_dedup": len(rules),
            "method": "embedding" if (not cfg.dry_run and hasattr(llm, 'embed')) else "keyword",
        })
        dynamic = DynamicRules(rules=rules, prompt_id=prompt_id, version=self.prompts.get(prompt_id).version)
        store.write_json("rules.json", {"rules": rules, "prompt_id": prompt_id})
        return dynamic

    def decide_ready(self, store: RunStore, cfg: AgentRunConfig, llm, static_map: StaticMap, rules: DynamicRules) -> bool:
        prompt_id = "decide_ready_v1"
        rendered = self.prompts.render(
            prompt_id,
            static_json=json.dumps(static_map.items, ensure_ascii=False),
            rules_json=json.dumps(rules.rules, ensure_ascii=False),
            game_setting_block=self._game_setting_block(cfg),
        )
        store.log_event("prompt", {"prompt_id": prompt_id, "rendered": rendered[:4000]})
        resp = llm.call_json(rendered)
        ans = str(resp.cleaned_text).strip()
        store.log_event("llm_response", {"prompt_id": prompt_id, "cleaned": ans[:200]})
        ready = ans.lower().startswith("yes") or ans.startswith("是")
        store.write_json("ready.json", {"ready": ready, "prompt_id": prompt_id})
        return ready

    # -------- 生成模型板块（三分支）--------
    def generate_world_models(
        self,
        store: RunStore,
        cfg: AgentRunConfig,
        llm,
        transitions: List[Transition],
        static_map: StaticMap,
        rules: DynamicRules,
    ) -> List[WorldModelCandidate]:
        candidates: List[WorldModelCandidate] = []
        static_seed = self._build_static_seed(transitions)
        dynamic_rows = self._build_experience_records(cfg, transitions)
        exp_payload = {
            "static_seed": static_seed,
            "dynamic_records": dynamic_rows,
        }

        wm_cap = resolve_wm_experience_json_max_chars(cfg)
        session_path = getattr(cfg, "session_path", None) or os.path.join(
            self.repo_root, "games", cfg.game, "sessions", cfg.level, "last_session.json"
        )
        physics_spec_block = self._physics_spec_block(cfg, transitions) if cfg.use_physics_spec else ""

        # branch 1: experiences only
        exp_branch = self._wm_branch_for_mode(cfg, "exp")
        pid = self._wm_generate_prompt_ids(cfg, exp_branch)
        exp_json, used_rows, llm_sampled_rows = self._serialize_experience_with_budget(cfg, exp_payload, max_chars=wm_cap)
        self._persist_llm_entropy_selection(
            store,
            cfg,
            session_path=session_path,
            total_transitions=len(transitions),
            wm_experience_json_max_chars=wm_cap,
            sampled_rows=llm_sampled_rows,
        )
        store.write_json("debug_generate_wm_exp_input.json", {"used_rows": used_rows if used_rows else len(dynamic_rows), "payload": json.loads(exp_json)})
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
        store.log_event("exp_payload", {
            "wm_experience_json_max_chars": wm_cap,
            "total_rows": len(dynamic_rows),
            "used_rows": used_rows if used_rows else len(dynamic_rows),
        })
        store.log_event("prompt", {"prompt_id": pid, "rendered": rendered[:4000]})
        resp = llm.call_code(rendered)
        store.log_event("llm_response", {"prompt_id": pid, "cleaned": resp.cleaned_text[:4000]})
        code = resp.cleaned_text
        store.write_wm_code(exp_branch.value, code)
        candidates.append(WorldModelCandidate(branch=exp_branch, code=code, prompt_id=pid, version=self.prompts.get(pid).version))

        # branch 2: static+rules（可选，默认关闭以简化流程）
        if cfg.generate_wm_static_rules_branch:
            pid = "generate_wm_static_rules_v1"
            rendered = self.prompts.render(
                pid,
                static_json=json.dumps(static_map.items, ensure_ascii=False),
                rules_json=json.dumps(rules.rules, ensure_ascii=False),
                physics_spec_block=physics_spec_block,
                game_setting_block=self._game_setting_block(cfg),
            )
            self._write_prompt_text(store, pid, rendered, "11_generate_wm_static_rules")
            store.log_event("prompt", {"prompt_id": pid, "rendered": rendered[:4000]})
            resp = llm.call_code(rendered)
            store.log_event("llm_response", {"prompt_id": pid, "cleaned": resp.cleaned_text[:4000]})
            code = resp.cleaned_text
            store.write_wm_code(WorldModelBranch.STATIC_RULES.value, code)
            candidates.append(WorldModelCandidate(branch=WorldModelBranch.STATIC_RULES, code=code, prompt_id=pid, version=self.prompts.get(pid).version))

        # branch 3 (或 2): all（与 exp 共用同一经验 JSON 字符上限；可关闭以只跑 exp）
        if cfg.generate_wm_all_branch:
            all_branch = self._wm_branch_for_mode(cfg, "all")
            pid = self._wm_generate_prompt_ids(cfg, all_branch)
            all_json, used_rows_all, _ = self._serialize_experience_with_budget(cfg, exp_payload, max_chars=wm_cap)
            store.write_json("debug_generate_wm_all_input.json", {"used_rows": used_rows_all if used_rows_all else len(dynamic_rows), "payload": json.loads(all_json)})
            store.log_event("all_payload", {
                "wm_experience_json_max_chars": wm_cap,
                "total_rows": len(dynamic_rows),
                "used_rows": used_rows_all if used_rows_all else len(dynamic_rows),
            })
            all_render_kwargs = dict(
                experiences_json=all_json,
                static_json=json.dumps(static_map.items, ensure_ascii=False),
                rules_json=json.dumps(rules.rules, ensure_ascii=False),
                physics_spec_block=physics_spec_block,
                game_setting_block=self._game_setting_block(cfg),
                **self._game_prompt_kwargs(cfg),
            )
            if getattr(cfg, "wm_direct_patch_synthesis", False):
                all_render_kwargs["wm_api_patch_block"] = self._wm_api_patch_block(cfg)
            rendered = self.prompts.render(pid, **all_render_kwargs)
            self._write_prompt_text(store, pid, rendered, f"12_{all_branch.value}")
            store.log_event("prompt", {"prompt_id": pid, "rendered": rendered[:4000]})
            resp = llm.call_code(rendered)
            store.log_event("llm_response", {"prompt_id": pid, "cleaned": resp.cleaned_text[:4000]})
            code = resp.cleaned_text
            store.write_wm_code(all_branch.value, code)
            candidates.append(WorldModelCandidate(branch=all_branch, code=code, prompt_id=pid, version=self.prompts.get(pid).version))

        return candidates

    # -------- 修改模型板块（补强）--------
    def patch_world_model(self, store: RunStore, cfg: AgentRunConfig, llm, candidate: WorldModelCandidate) -> WorldModelCandidate:
        pid = "patch_wm_utils_v1"
        rendered = self.prompts.render(pid, code=candidate.code, **self._game_prompt_kwargs(cfg))
        self._write_prompt_text(store, pid, rendered, f"20_patch_{candidate.branch.value}")
        store.log_event("prompt", {"prompt_id": pid, "rendered": rendered[:4000]})
        resp = llm.call_code(rendered)
        store.log_event("llm_response", {"prompt_id": pid, "cleaned": resp.cleaned_text[:4000]})

        patched = WorldModelCandidate(
            branch=candidate.branch,
            code=resp.cleaned_text,
            prompt_id=pid,
            version=self.prompts.get(pid).version,
            artifacts=dict(candidate.artifacts),
        )
        store.write_wm_code(candidate.branch.value + "_patched", patched.code)
        return patched

    # -------- 端到端 --------
    def run(self, cfg: AgentRunConfig) -> Dict[str, Any]:
        store = RunStore(cfg.exp_dir, cfg.run_id)
        if cfg.resume:
            store.log_event("run_resume", {"config": cfg.__dict__})
        else:
            store.log_event("run_start", {"config": cfg.__dict__})

        if getattr(cfg, "bootstrap_from_run", None) and not cfg.resume:
            self._bootstrap_from_run(store, str(cfg.bootstrap_from_run))

        # 选择 LLM client
        llm = DummyLLMClient() if cfg.dry_run else DeepInfraClient(
            api_key_env=cfg.deepinfra_api_key_env,
            base_url=cfg.deepinfra_base_url,
            model=cfg.deepinfra_model,
            timeout=cfg.deepinfra_timeout,
            temperature=cfg.deepinfra_temperature,
            top_p=cfg.deepinfra_top_p,
        )

        game_dir = os.path.join(self.repo_root, "games", cfg.game)

        # 1) collect
        transitions_path = os.path.join(str(store.data_dir), "transitions.jsonl")
        if os.path.exists(transitions_path):
            transitions = _load_transitions_jsonl(transitions_path)
            store.log_event("reuse_stage", {"stage": "collect_experiences", "source": transitions_path, "count": len(transitions)})
        else:
            transitions = self.collect_experiences(store, cfg, game_dir)

        store.log_event(
            "context_budget_resolve",
            {
                "llm_context_window_tokens": getattr(cfg, "llm_context_window_tokens", None),
                "wm_experience_json_max_chars": resolve_wm_experience_json_max_chars(cfg),
                "entropy_row_budget": resolve_entropy_row_budget(cfg, len(transitions)),
                "refinement_lookahead_prompt_max_steps_resolved": resolve_refinement_lookahead_prompt_max_steps(
                    cfg, len(transitions)
                ),
            },
        )

        # 2) induce static / rules
        static_map = self._load_static_map_from_store(store)
        if static_map is None:
            static_map = self.induce_static(store, cfg, llm, transitions)
        else:
            store.log_event("reuse_stage", {"stage": "induce_static", "source": "data/static.json"})

        rules = self._load_rules_from_store(store)
        if rules is None:
            rules = self.induce_rules(store, cfg, llm, transitions)
        else:
            store.log_event("reuse_stage", {"stage": "induce_rules", "source": "data/rules.json", "count": len(rules.rules)})

        # 3) decide ready
        ready = self._load_ready_from_store(store)
        if ready is None:
            ready = self.decide_ready(store, cfg, llm, static_map, rules)
            store.log_event("decide_ready", {"ready": ready})
        else:
            store.log_event("reuse_stage", {"stage": "decide_ready", "source": "data/ready.json", "ready": ready})

        # 4) generate world models（默认 exp；可选 all / static_rules）
        wm_branches = [self._wm_branch_for_mode(cfg, "exp")]
        if cfg.generate_wm_all_branch:
            wm_branches.append(self._wm_branch_for_mode(cfg, "all"))
        if cfg.generate_wm_static_rules_branch:
            wm_branches = [
                self._wm_branch_for_mode(cfg, "exp"),
                WorldModelBranch.STATIC_RULES,
            ]
            if cfg.generate_wm_all_branch:
                wm_branches.append(self._wm_branch_for_mode(cfg, "all"))
        candidates = []
        if cfg.resume:
            candidates = [
                self._load_wm_candidate_from_store(store, branch, patched=False)
                for branch in wm_branches
            ]
            if all(c is not None for c in candidates):
                candidates = [c for c in candidates if c is not None]
                store.log_event("resume_stage", {"stage": "generate_world_models", "source": "artifacts/wm/*.py"})
            else:
                candidates = self.generate_world_models(store, cfg, llm, transitions, static_map, rules)
        else:
            candidates = self.generate_world_models(store, cfg, llm, transitions, static_map, rules)

        store.log_event("wm_pipeline", {
            "branches": [c.branch.value for c in candidates],
            "run_wm_patch": cfg.run_wm_patch,
            "run_wm_refinement": cfg.run_wm_refinement,
            "wm_direct_patch_synthesis": bool(getattr(cfg, "wm_direct_patch_synthesis", False)),
        })

        # 5) patch（可选；direct synthesis 模式应关闭）
        patched_candidates: List[WorldModelCandidate] = []
        if cfg.run_wm_patch and not getattr(cfg, "wm_direct_patch_synthesis", False):
            if cfg.resume:
                patched_candidates = []
                all_found = True
                for candidate in candidates:
                    patched = self._load_wm_candidate_from_store(store, candidate.branch, patched=True)
                    if patched is None:
                        all_found = False
                        break
                    patched_candidates.append(patched)
                if all_found and patched_candidates:
                    store.log_event("resume_stage", {"stage": "patch_world_model", "source": "artifacts/wm/*_patched.py"})
                else:
                    patched_candidates = [self.patch_world_model(store, cfg, llm, c) for c in candidates]
            else:
                patched_candidates = [self.patch_world_model(store, cfg, llm, c) for c in candidates]
        else:
            patched_candidates = list(candidates)

        # 6) refinement（可选）
        refined_candidates: List[WorldModelCandidate] = []
        tracked_types_cfg: Sequence[str] = tuple(cfg.tracked_types) if cfg.tracked_types else ("Player", "Skull", "Key")
        if cfg.run_wm_refinement and not cfg.dry_run:
            from .entropy_selection_store import load_selected_timesteps_for_run

            game_dir_refine = os.path.join(self.repo_root, "games", cfg.game)
            entropy_ts, entropy_source = load_selected_timesteps_for_run(
                str(store.run_dir),
                game_dir=game_dir_refine,
                level=str(getattr(cfg, "level", "default") or "default"),
            )
            refine_dynamic_rows = self._build_dynamic_records(transitions)
            if entropy_ts:
                refine_fallback_indices = sorted(int(t) for t in entropy_ts)
                ts_set = set(refine_fallback_indices)
                refine_entropy_rows = [r for r in refine_dynamic_rows if int(r.get("t", -1)) in ts_set]
                refine_budget = len(refine_fallback_indices)
                refine_eval_source = entropy_source or "entropy_selected.json"
            else:
                refine_budget = resolve_entropy_row_budget(cfg, len(transitions))
                refine_budget = max(8, refine_budget) if refine_budget > 0 else 8
                refine_entropy_rows = self._select_high_entropy_rows(refine_dynamic_rows, budget=refine_budget)
                refine_fallback_indices = [int(r["t"]) for r in refine_entropy_rows if "t" in r]
                refine_eval_source = "recomputed_entropy_row_budget"
            target_hit_rate = float(getattr(cfg, "refinement_target_hit_rate", 0.95))
            scores_by_timestep = [
                {
                    "t": int(r["t"]),
                    "action": str(r.get("action", "")),
                    "entropy_score": round(self._row_entropy_score(r), 3),
                    "death_reset_meta": bool(r.get("death_reset")),
                    "event_snippet": (
                        str(r.get("event", ""))[:200] + "…"
                        if len(str(r.get("event", ""))) > 200
                        else str(r.get("event", "") or "")
                    ),
                    "changed_types": sorted(
                        {
                            str(c.get("type"))
                            for c in (r.get("changed_objects") or [])
                            if c.get("type") is not None
                        }
                    ),
                }
                for r in refine_entropy_rows
                if isinstance(r.get("t"), int)
            ]
            entropy_pool_path = ""
            try:
                ap = store.artifacts_dir / "refinement_entropy_pool.json"
                ap.write_text(
                    json.dumps(
                        {
                            "budget": refine_budget,
                            "count": len(refine_fallback_indices),
                            "timesteps_chronological": refine_fallback_indices,
                            "scores_by_timestep": scores_by_timestep,
                            "rows_full": refine_entropy_rows,
                            "note": "entropy_score = _row_entropy_score 启发式，非 Shannon 熵；rows_full 为动态记录全量字典。",
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                entropy_pool_path = str(ap)
            except Exception as ew:  # noqa: BLE001
                entropy_pool_path = f"<write_failed:{ew}>"
            store.log_event(
                "refinement_entropy_pool",
                {
                    "budget": refine_budget,
                    "count": len(refine_fallback_indices),
                    "timesteps_chronological": refine_fallback_indices,
                    "scores_by_timestep": scores_by_timestep,
                    "artifact_path": entropy_pool_path,
                    "eval_source": refine_eval_source,
                    "aligned_with_final_eval": bool(entropy_ts),
                    "target_hit_rate": target_hit_rate,
                },
            )
            for pc in patched_candidates:
                try:
                    refined, diag_history = refine_world_model(
                        candidate=pc,
                        transitions=transitions,
                        llm=llm,
                        prompts=self.prompts,
                        store=store,
                        max_iterations=3,
                        target_hit_rate=target_hit_rate,
                        tracked_types=tracked_types_cfg,
                        eval_indices=refine_fallback_indices,
                        entropy_row_dicts=refine_entropy_rows,
                        agent_cfg=cfg,
                        game_prompt_kwargs=self._game_prompt_kwargs(cfg),
                    )
                    refined_candidates.append(refined)
                    store.write_wm_code(f"{pc.branch.value}_refined", refined.code)
                    store.log_event("refinement_complete", {
                        "branch": pc.branch.value,
                        "iterations": len(diag_history),
                        "final_hit_rate": diag_history[-1].hit_rate if diag_history else 0.0,
                        "best_hit_rate": refined.artifacts.get("best_hit_rate"),
                        "best_iteration": refined.artifacts.get("best_iteration"),
                    })
                except Exception as e:
                    store.log_event("refinement_error", {
                        "branch": pc.branch.value,
                        "error": str(e),
                    })
                    refined_candidates.append(pc)
        else:
            refined_candidates = list(patched_candidates)

        # 7) evaluate + select
        #    优先复用 WM 生成时保存的熵选 timesteps（与 LLM 输入一致）
        from .entropy_selection_store import load_selected_timesteps_for_run

        game_dir = os.path.join(self.repo_root, "games", cfg.game)
        selected_step_indices, eval_source = load_selected_timesteps_for_run(
            str(store.run_dir),
            game_dir=game_dir,
            level=str(getattr(cfg, "level", "default") or "default"),
        )

        if not selected_step_indices:
            dynamic_rows = self._build_dynamic_records(transitions)
            eval_entropy_budget = resolve_entropy_row_budget(cfg, len(transitions))
            eval_entropy_budget = max(8, eval_entropy_budget) if eval_entropy_budget > 0 else 8
            selected_rows = self._select_high_entropy_rows(dynamic_rows, budget=eval_entropy_budget)
            selected_step_indices = {r["t"] for r in selected_rows if "t" in r}
            eval_source = "recomputed_entropy_row_budget"

        store.log_event("eval_split", {
            "selected_steps": len(selected_step_indices),
            "total_transitions": len(transitions),
            "entropy_selected_source": eval_source,
        })

        best, scores = select_best_candidate_singlestep(
            refined_candidates,
            transitions,
            selected_indices=selected_step_indices,
            random_sample_count=0,
        )
        store.write_json("selection.json", format_selection_json(best, scores))
        store.write_wm_code("selected", best.code)
        store.log_event("wm_selection", {
            "best": best.branch.value,
            "criterion": "player_selected_hit_rate",
            "scores": format_selection_json(best, scores)["scores"],
        })

        singlestep_report: Optional[Dict[str, Any]] = None
        if cfg.run_wm_directory_singlestep_eval and not cfg.dry_run:
            singlestep_report = evaluate_wm_directory_singlestep(
                str(store.wm_dir),
                transitions,
                tracked_types=("Player",),
                selected_indices=selected_step_indices,
                random_sample_count=0,
                use_inferred_motion=True,
                game=str(cfg.game) if getattr(cfg, "game", None) else None,
                level=str(getattr(cfg, "level", "default") or "default"),
            )
            store.write_json("evaluation_singlestep.json", singlestep_report)
            store.log_event("wm_singlestep_eval", {
                "n_files": len(singlestep_report.get("files") or []),
                "files_by_player_selected": (singlestep_report.get("files_by_player_selected") or [])[:8],
            })
        elif cfg.dry_run:
            store.log_event("wm_singlestep_eval", {"skipped": "dry_run"})

        store.log_event("run_end", {"best_branch": best.branch.value})

        out: Dict[str, Any] = {
            "run_dir": str(store.run_dir),
            "best_branch": best.branch.value,
            "selection": format_selection_json(best, scores),
            "artifacts": {
                "trace": str(store.trace_path),
                "wm_dir": str(store.wm_dir),
                "data_dir": str(store.data_dir),
            },
        }
        if singlestep_report is not None:
            out["evaluation_singlestep"] = {
                "path": str(store.data_dir / "evaluation_singlestep.json"),
                "files_by_player_selected": singlestep_report.get("files_by_player_selected"),
            }
        return out


def build_default_config(repo_root: str, game: str, level: str, version: str, dry_run: bool = False) -> AgentRunConfig:
    exp_dir = os.path.join(repo_root, "experiments", "mindstudio", f"{game}_{version}")
    run_id = _now_run_id()
    return AgentRunConfig(game=game, level=level, exp_dir=exp_dir, run_id=run_id, dry_run=dry_run)

