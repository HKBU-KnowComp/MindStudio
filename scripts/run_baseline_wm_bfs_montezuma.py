#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在 poe-world 两条 baseline 世界模型上跑与 mindstudio 相同的 WM-BFS（shuffle 多路径），
并将全过程与结果写入日志 + JSON。

- worldcoder：使用 baselines/worldcoder 内置的 Montezuma transition 模板（--wc-seed 0/1/2）。
- poeworld：从 saved_checkpoints_MontezumaRevenge_basic17 各 obj_type 的 final.pickle 组装 WorldModel
  （需 saved_data/obs_MontezumaRevenge_basic17.pickle 以枚举物体类型）。

依赖（与 poe-world 训练环境一致）：
  - Python 能 import poe-world（默认 ``--poe-root /data/ydongbl/poe-world``）
  - ``omegaconf``、``torch``、以及 poe-world 的 learners/classes 依赖
  - BFS 起点使用 ``saved_data/obs_MontezumaRevenge<obs_suffix>.pickle`` 首帧，无需 gymnasium 做 reset

示例：

  python scripts/run_baseline_wm_bfs_montezuma.py \\
    --poe-root /data/ydongbl/poe-world \\
    --baselines worldcoder,poeworld \\
    --num-plans 5 \\
    --out-dir experiments/baseline_wm_bfs_logs

环境变量（与 poe-world 一致）：若 ObjModelLearner 初始化 LLM 失败，可设置 DEEPINFRA_API_KEY 等。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from mindstudio.planning.wm_montezuma_bfs import find_distinct_plans_shuffle, WmPlanResult


def _setup_logging(out_dir: str, tag: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(out_dir, f"baseline_wm_bfs_{tag}_{ts}.log")
    json_path = os.path.join(out_dir, f"baseline_wm_bfs_{tag}_{ts}.json")

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    return log_path, json_path


def _poe_sys_path(poe_root: str, *, need_ocatari: bool = False) -> None:
    """poe-world 根目录必须在 path 最前；仅当要跑真实 Atari reset 时才需 OC_Atari。"""
    r = os.path.abspath(poe_root)
    if r not in sys.path:
        sys.path.insert(0, r)
    if need_ocatari:
        oc = os.path.join(r, "OC_Atari")
        if os.path.isdir(oc) and oc not in sys.path:
            sys.path.insert(0, oc)


def _objlist_state_key(state: Any) -> str:
    """state.ol 为 ObjList（poe-world）。"""
    ol = getattr(state, "ol", None)
    if ol is None:
        return "null"
    parts: List[Any] = []
    try:
        objs = getattr(ol, "objs", []) or []
        for o in sorted(objs, key=lambda x: int(getattr(x, "id", 0))):
            parts.append(
                (
                    getattr(o, "obj_type", ""),
                    int(getattr(o, "x", 0)),
                    int(getattr(o, "y", 0)),
                    int(getattr(o, "deleted", 0) or 0),
                )
            )
    except Exception as e:
        return f"err:{e}"
    return json.dumps(parts, separators=(",", ":"))


def _goal_key_collected(state: Any) -> bool:
    ol = getattr(state, "ol", None)
    if ol is None:
        return False
    for o in getattr(ol, "objs", []) or []:
        if getattr(o, "obj_type", "") == "key" and int(getattr(o, "deleted", 0) or 0) == 1:
            return True
    return False


@dataclass
class _OLState:
    ol: Any


def _load_atari_observations_in_poe_root(
    poe_root: str, identifier: str
) -> Tuple[Any, Any, Any]:
    """
    poe-world/data/atari.py 使用相对路径 saved_data/obs_<id>.pickle，
    必须从 poe-world 仓库根目录作为 cwd 打开；在 mindstudio 目录下跑脚本时需先 chdir。
    """
    _poe_sys_path(poe_root, need_ocatari=False)
    root = os.path.abspath(poe_root)
    old = os.getcwd()
    os.chdir(root)
    try:
        from data.atari import load_atari_observations

        return load_atari_observations(identifier)
    finally:
        os.chdir(old)


def _initial_ol_from_saved_obs(poe_root: str, obs_suffix: str) -> Any:
    """用 saved_data/obs_<task+suffix>.pickle 的第一帧作为 BFS 起点（不依赖 gymnasium/OCAtari reset）。"""
    tag = f"MontezumaRevenge{obs_suffix}"
    observations, _a, _g = _load_atari_observations_in_poe_root(poe_root, tag)
    ol0 = observations[0]
    inner = ol0.convert_to_obj_list() if hasattr(ol0, "convert_to_obj_list") else ol0
    return inner


def _run_worldcoder_bfs(
    *,
    poe_root: str,
    cfg: Any,
    wc_seed: int,
    actions: Sequence[str],
    num_plans: int,
    max_depth: int,
    max_nodes: int,
    base_seed: int,
    max_search_attempts: int,
    progress_every: int,
    log: Callable[[str], None],
) -> List[WmPlanResult]:
    _poe_sys_path(poe_root, need_ocatari=False)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from classes.helper import set_global_constants
    from baselines.worldcoder.worldcoder import WorldCoderModel, montezuma_world_model_s0
    from baselines.worldcoder import worldcoder as wc

    code_map = {
        0: montezuma_world_model_s0,
        1: wc.montezuma_world_model_s1,
        2: wc.montezuma_world_model_s2,
    }
    if wc_seed not in code_map:
        raise ValueError(f"wc-seed must be 0,1,2 got {wc_seed}")
    code = code_map[wc_seed]

    set_global_constants("MontezumaRevenge")
    wm = WorldCoderModel(cfg, code)
    init_inner = _initial_ol_from_saved_obs(poe_root, str(cfg.obs_suffix))

    def init_fn() -> _OLState:
        return _OLState(init_inner.deepcopy())

    def step_fn(st: _OLState, action: str) -> None:
        try:
            nxt = wm.sample_next_scene(st.ol, action, memory=None, det=True)
        except Exception as ex:
            logging.getLogger(__name__).debug("worldcoder step exception: %s", ex)
            return
        if nxt is not None and hasattr(nxt, "objs") and len(getattr(nxt, "objs", [])) == 0:
            logging.getLogger(__name__).debug("worldcoder returned empty ObjList; keeping state")
            return
        st.ol = nxt

    return find_distinct_plans_shuffle(
        init_fn=init_fn,
        step_fn=step_fn,
        action_space=actions,
        is_goal=_goal_key_collected,
        num_plans=num_plans,
        max_depth=max_depth,
        max_nodes=max_nodes,
        base_seed=base_seed,
        max_search_attempts=max_search_attempts,
        progress_every=progress_every,
        state_key_fn=lambda st: _objlist_state_key(st),
        log=log,
    )


def _load_poeworld_composed(
    poe_root: str,
    cfg: Any,
) -> Tuple[Any, Any]:
    """从各 obj_type/final.pickle 组装 learners.models.WorldModel，并返回首帧 ObjList 供 BFS 起点。"""
    _poe_sys_path(poe_root, need_ocatari=False)
    from learners.obj_model_learner import ObjModelLearner
    from learners.models import WorldModel
    from classes.helper import set_global_constants

    set_global_constants("MontezumaRevenge")

    observations, _actions, _gs = _load_atari_observations_in_poe_root(
        poe_root, "MontezumaRevenge" + str(cfg.obs_suffix)
    )
    init_inner = observations[0]
    init_inner = (
        init_inner.convert_to_obj_list() if hasattr(init_inner, "convert_to_obj_list") else init_inner
    )
    obj_type_dict: Dict[str, bool] = {}
    for obs in observations:
        for obj in obs:
            if cfg.world_model_learner.exclude_score_objects and getattr(
                obj, "obj_type", ""
            ) in ["playerscore", "enemyscore", "score", "timer", "lifecount", "life"]:
                continue
            obj_type_dict[obj.obj_type] = True
    obj_types = list(obj_type_dict.keys())
    logging.info("poeworld obj_types from observations: %s", obj_types)

    old = os.getcwd()
    os.chdir(poe_root)
    try:
        obj_type_models = []
        constraints = None
        for obj_type in obj_types:
            oml = ObjModelLearner(cfg, obj_type, False, [], [], [], [])
            if not oml.load(None):
                raise RuntimeError(f"failed to load checkpoint for obj_type={obj_type}")
            obj_type_models.append(oml.return_obj_type_model())
            if obj_type == "player":
                constraints = oml.return_constraints()
        return WorldModel(obj_type_models, constraints), init_inner
    finally:
        os.chdir(old)


def _run_poeworld_bfs(
    *,
    poe_root: str,
    cfg: Any,
    actions: Sequence[str],
    num_plans: int,
    max_depth: int,
    max_nodes: int,
    base_seed: int,
    max_search_attempts: int,
    progress_every: int,
    log: Callable[[str], None],
) -> List[WmPlanResult]:
    _poe_sys_path(poe_root, need_ocatari=False)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    world_model, init_inner = _load_poeworld_composed(poe_root, cfg)
    world_model.clear_cache()

    def init_fn() -> _OLState:
        return _OLState(init_inner.deepcopy())

    def step_fn(st: _OLState, action: str) -> None:
        try:
            nxt = world_model.sample_next_scene(st.ol, action, memory=None, det=True)
        except Exception as ex:
            logging.getLogger(__name__).debug("poeworld step exception: %s", ex)
            return
        if nxt is not None and hasattr(nxt, "objs") and len(getattr(nxt, "objs", [])) == 0:
            logging.getLogger(__name__).debug("poeworld returned empty ObjList; keeping state")
            return
        st.ol = nxt

    return find_distinct_plans_shuffle(
        init_fn=init_fn,
        step_fn=step_fn,
        action_space=actions,
        is_goal=_goal_key_collected,
        num_plans=num_plans,
        max_depth=max_depth,
        max_nodes=max_nodes,
        base_seed=base_seed,
        max_search_attempts=max_search_attempts,
        progress_every=progress_every,
        state_key_fn=lambda st: _objlist_state_key(st),
        log=log,
    )


def _load_poe_montezuma_cfg(poe_root: str, method: str) -> Any:
    """合并 poe-world/conf/config.yaml 与 montezuma.yaml；不依赖 hydra.compose。"""
    try:
        from omegaconf import OmegaConf
    except ImportError as e:
        raise RuntimeError(
            "需要 omegaconf：pip install omegaconf（与 poe-world 环境一致）"
        ) from e

    conf_dir = os.path.join(os.path.abspath(poe_root), "conf")
    base = OmegaConf.load(os.path.join(conf_dir, "config.yaml"))
    mont = OmegaConf.load(os.path.join(conf_dir, "montezuma.yaml"))
    cfg = OmegaConf.merge(base, mont)
    OmegaConf.update(cfg, "method", method)
    ck = os.path.join(os.path.abspath(poe_root), "saved_checkpoints_MontezumaRevenge_basic17")
    OmegaConf.update(cfg, "checkpoint_folder", ck)
    if cfg.get("database_path") is None:
        OmegaConf.update(
            cfg,
            "database_path",
            f"completions_atari_{str(cfg.task).lower()}{'' if cfg.seed == 0 else f'_s{cfg.seed}'}.db",
        )
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Baseline WM（WorldCoder / PoEWorld）Montezuma BFS + 日志")
    parser.add_argument("--poe-root", type=str, default="/data/ydongbl/poe-world")
    parser.add_argument(
        "--baselines",
        type=str,
        default="worldcoder,poeworld",
        help="逗号分隔：worldcoder, poeworld",
    )
    parser.add_argument("--num-plans", type=int, default=5)
    parser.add_argument("--max-depth", type=int, default=100)
    parser.add_argument("--max-nodes", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-search-attempts", type=int, default=0)
    parser.add_argument("--bfs-progress-every", type=int, default=20000)
    parser.add_argument("--wc-seed", type=int, default=0, help="WorldCoder 模板 0/1/2")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="日志与 JSON 输出目录（默认 mindstudio/experiments/baseline_wm_bfs_logs）",
    )
    args = parser.parse_args()

    poe_root = os.path.abspath(args.poe_root)
    if not os.path.isdir(poe_root):
        print(f"[error] poe-root 不是目录: {poe_root}", file=sys.stderr)
        return 2

    out_dir = args.out_dir
    if not out_dir:
        out_dir = os.path.join(_repo_root, "experiments", "baseline_wm_bfs_logs")
    out_dir = os.path.abspath(out_dir)

    tags = "_".join(x.strip() for x in args.baselines.split(",") if x.strip())
    log_path, json_path = _setup_logging(out_dir, tags or "run")
    log = logging.getLogger("baseline_wm_bfs")

    log.info("poe_root=%s", poe_root)
    log.info("baselines=%s wc_seed=%s", args.baselines, args.wc_seed)

    # 与 poe-world classes/game_utils/montezuma.py MONTEZUMA_REVENGE_ACTIONS 一致（避免未装依赖时 import 失败）
    actions: List[str] = [
        "NOOP",
        "UP",
        "DOWN",
        "RIGHT",
        "LEFT",
        "FIRE",
        "LEFTFIRE",
        "RIGHTFIRE",
    ]

    summary: Dict[str, Any] = {
        "poe_root": poe_root,
        "actions": actions,
        "num_plans_requested": args.num_plans,
        "max_depth": args.max_depth,
        "max_nodes": args.max_nodes,
        "wc_seed": args.wc_seed,
        "results": {},
        "log_file": log_path,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    for name in [x.strip() for x in args.baselines.split(",") if x.strip()]:
        log.info("========== baseline=%s ==========", name)
        try:
            if name == "worldcoder":
                cfg = _load_poe_montezuma_cfg(poe_root, "worldcoder")
                plans = _run_worldcoder_bfs(
                    poe_root=poe_root,
                    cfg=cfg,
                    wc_seed=args.wc_seed,
                    actions=actions,
                    num_plans=args.num_plans,
                    max_depth=args.max_depth,
                    max_nodes=args.max_nodes,
                    base_seed=args.seed,
                    max_search_attempts=max(0, args.max_search_attempts),
                    progress_every=max(0, args.bfs_progress_every),
                    log=lambda m: log.info(m),
                )
            elif name == "poeworld":
                cfg = _load_poe_montezuma_cfg(poe_root, "poe")
                plans = _run_poeworld_bfs(
                    poe_root=poe_root,
                    cfg=cfg,
                    actions=actions,
                    num_plans=args.num_plans,
                    max_depth=args.max_depth,
                    max_nodes=args.max_nodes,
                    base_seed=args.seed,
                    max_search_attempts=max(0, args.max_search_attempts),
                    progress_every=max(0, args.bfs_progress_every),
                    log=lambda m: log.info(m),
                )
            else:
                log.error("unknown baseline name: %s", name)
                summary["results"][name] = {"error": f"unknown baseline {name}"}
                continue

            summary["results"][name] = {
                "num_plans_found": len(plans),
                "plans": [
                    {
                        "success": p.success,
                        "plan_length": len(p.actions),
                        "num_nodes_expanded": p.num_nodes_expanded,
                        "error": p.error,
                        "actions": p.actions,
                    }
                    for p in plans
                ],
            }
            log.info("baseline %s: found %s plans", name, len(plans))
        except Exception as e:
            log.exception("baseline %s failed", name)
            summary["results"][name] = {"error": str(e)}

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("JSON 已写入: %s", json_path)
    print(json.dumps({"log_file": log_path, "json_file": json_path}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
