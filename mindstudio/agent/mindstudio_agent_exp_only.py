from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .llm import DeepInfraClient, DummyLLMClient
from .prompt_registry import PromptRegistry
from .schemas import AgentRunConfig, State, Transition, WorldModelBranch
from .storage import RunStore


def _now_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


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


class MindStudioAgentExpOnly:
    """
    Minimal pipeline that ONLY generates the experiences-only world model.

    Output:
      experiments/.../runs/<run_id>/artifacts/wm/generate_wm_exp.py
    """

    def __init__(self, repo_root: str, prompt_registry: Optional[PromptRegistry] = None):
        self.repo_root = repo_root
        self.prompts = prompt_registry or PromptRegistry.default(repo_root)

    @staticmethod
    def _extract_objects(state: State) -> List[Dict[str, Any]]:
        elements = state.elements or {}
        objs = elements.get("objects")
        return objs if isinstance(objs, list) else []

    @staticmethod
    def _brief_obj(obj: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "type": obj.get("type") or obj.get("obj_type"),
            "x": obj.get("x"),
            "y": obj.get("y"),
            "w": obj.get("w"),
            "h": obj.get("h"),
        }

    def _build_dynamic_records(self, transitions: List[Transition]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for i, t in enumerate(transitions):
            rows.append(
                {
                    "t": i,
                    "action": t.action,
                    "state": {
                        "objects": [self._brief_obj(o) for o in self._extract_objects(t.state)],
                    },
                    "next_state": {
                        "objects": [self._brief_obj(o) for o in self._extract_objects(t.next_state)],
                    },
                    "event": t.event,
                    "done": t.done,
                }
            )
        return rows

    @staticmethod
    def _sample_records(records: List[Any], max_records: int) -> List[Any]:
        if max_records <= 0 or len(records) <= max_records:
            return records
        step = max(1, len(records) // max_records)
        return records[::step][:max_records]

    def run(self, cfg: AgentRunConfig, *, max_records: int = 100) -> Dict[str, Any]:
        if not getattr(cfg, "run_id", None):
            cfg.run_id = _now_run_id()

        store = RunStore(cfg.exp_dir, cfg.run_id)
        store.log_event("run_start_exp_only", {"config": cfg.__dict__, "max_records": max_records})

        llm = DummyLLMClient() if cfg.dry_run else DeepInfraClient(
            api_key_env=cfg.deepinfra_api_key_env,
            base_url=cfg.deepinfra_base_url,
            model=cfg.deepinfra_model,
            timeout=cfg.deepinfra_timeout,
            temperature=cfg.deepinfra_temperature,
            top_p=cfg.deepinfra_top_p,
        )

        transitions_path = os.path.join(str(store.data_dir), "transitions.jsonl")
        if os.path.exists(transitions_path):
            transitions = _load_transitions_jsonl(transitions_path)
            store.log_event("load_transitions", {"source": "data/transitions.jsonl", "count": len(transitions)})
        else:
            session_path = getattr(cfg, "session_path", None)
            if not session_path or not os.path.exists(session_path):
                raise FileNotFoundError(
                    f"Need transitions.jsonl or a valid cfg.session_path; got session_path={session_path}"
                )
            # Reuse full agent's session->transitions logic by importing lazily (avoid circular imports).
            from .mindstudio_agent import _load_session_transitions

            transitions = _load_session_transitions(session_path)
            store.append_transitions(transitions)
            store.log_event("collect_experiences", {"session_path": session_path, "count": len(transitions)})

        dynamic_rows = self._build_dynamic_records(transitions)
        sampled = self._sample_records(dynamic_rows, max_records=max_records)
        payload = {
            "dynamic_records": sampled,
            "note": f"sampled {len(sampled)}/{len(dynamic_rows)} records for exp-only wm generation",
        }

        store.write_json("debug_generate_wm_exp_only_input.json", {"used_rows": len(sampled), "payload": payload})
        from .mindstudio_agent import MindStudioAgent

        physics_spec_block = MindStudioAgent(self.repo_root)._physics_spec_block(cfg, transitions)
        store.log_event(
            "physics_spec",
            {"enabled": bool(cfg.use_physics_spec), "spec": physics_spec_block if cfg.use_physics_spec else ""},
        )
        rendered = self.prompts.render(
            "generate_wm_exp_v1",
            experiences_json=json.dumps(payload, ensure_ascii=False),
            physics_spec_block=physics_spec_block if cfg.use_physics_spec else "",
        )
        store.write_json("debug_generate_wm_exp_only_prompt_meta.json", {"prompt_id": "generate_wm_exp_v1", "chars": len(rendered)})
        store.log_event("prompt", {"prompt_id": "generate_wm_exp_v1", "chars": len(rendered), "rendered": rendered[:4000]})

        resp = llm.call_code(rendered)
        store.log_event("llm_response", {"prompt_id": "generate_wm_exp_v1", "cleaned": resp.cleaned_text[:4000]})

        out_path = store.write_wm_code(WorldModelBranch.EXP_ONLY.value, resp.cleaned_text)
        store.log_event("write_wm", {"branch": WorldModelBranch.EXP_ONLY.value, "path": out_path})
        store.log_event("run_end_exp_only", {"branch": WorldModelBranch.EXP_ONLY.value})

        return {
            "run_dir": str(store.run_dir),
            "wm_path": out_path,
            "branch": WorldModelBranch.EXP_ONLY.value,
            "artifacts": {
                "trace": str(store.trace_path),
                "wm_dir": str(store.wm_dir),
                "data_dir": str(store.data_dir),
            },
        }

