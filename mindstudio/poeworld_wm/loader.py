"""
按 PoEWorld `run.py` 的合成路径加载 checkpoint：`PoEWorldLearner.synthesize_world_model`
对每个 obj_type 调 `infer_moe()` → 先试 `load(None)` 读 `final.pickle`。

需在 import 之前将 `poe_root` 加入 `sys.path`（本模块不负责改 path，由调用方处理）。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Tuple

from omegaconf import OmegaConf

log = logging.getLogger(__name__)


def load_poe_world_model(
    *,
    poe_root: str,
    checkpoint_folder: str,
    obs_dataset_key: str = "MontezumaRevenge_basic17",
    det_world_model: bool = True,
    provider: str = "deepinfra",
    obj_type: str = "all",
) -> Tuple[Any, Any, Any]:
    """
    Returns:
      (world_model, omegaconf_cfg, learner)

    ``obj_type`` controls which object models PoE will (try to) load /
    synthesize.

    * ``'all'``                 -- the full compositional WM (every type in obs).
    * a single name like        ``'player'``
                                -- only that object's ``final.pickle`` is loaded;
                                  unmodeled types are carried over unchanged
                                  from the input ObjList at every step
                                  (``replace_objs_w_specified_types``).
    * a comma-separated list    ``'player,skull'``
                                -- load only those types. Implemented by
                                  monkey-patching ``_all_obj_types_in_obs``
                                  on the constructed learner so that
                                  ``synthesize_world_model`` only iterates
                                  over the requested subset.
    """
    poe_root = os.path.abspath(poe_root)
    checkpoint_folder = os.path.abspath(checkpoint_folder)
    if not os.path.isdir(checkpoint_folder):
        raise FileNotFoundError(f"poe checkpoint 目录不存在: {checkpoint_folder}")

    import sys

    _iface = os.path.join(poe_root, "openai-hf-interface")
    if os.path.isdir(_iface) and _iface not in sys.path:
        sys.path.insert(0, _iface)
    if poe_root not in sys.path:
        sys.path.insert(0, poe_root)

    from openai_hf_interface import choose_provider

    cfg_path = os.path.join(poe_root, "conf", "config.yaml")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(cfg_path)

    cfg = OmegaConf.load(cfg_path)
    cfg.checkpoint_folder = checkpoint_folder
    cfg.det_world_model = bool(det_world_model)
    cfg.provider = provider
    cfg.post_synthesis_mode = "nothing"
    cfg.agent.initial_budget_iterations = 0
    cfg.database_path = cfg.database_path or os.path.join(
        poe_root, ".mindstudio_poeworld_llm_cache.db"
    )

    # 观测文件：poe-world/saved_data/obs_<MontezumaRevenge_basic17>.pickle（相对 poe_root）
    if not obs_dataset_key:
        raise ValueError("obs_dataset_key 不能为空（如 MontezumaRevenge_basic17）")
    _prefix_tasks = (
        ("MontezumaRevenge", "MontezumaRevenge"),
        ("Assault", "Assault"),
        ("Alien", "Alien"),
        ("Skiing", "Skiing"),
    )
    matched = False
    for prefix, task in _prefix_tasks:
        if obs_dataset_key.startswith(prefix):
            cfg.task = task
            cfg.obs_suffix = obs_dataset_key[len(prefix) :]
            if not str(cfg.obs_suffix).startswith("_"):
                cfg.obs_suffix = f"_{cfg.obs_suffix}"
            matched = True
            break
    if not matched:
        raise NotImplementedError(
            f"不支持的观测键（需 MontezumaRevenge* / Assault* / Alien* / Skiing*）：{obs_dataset_key}"
        )

    _ot = str(obj_type or "all").strip() or "all"
    _ot_filter: Tuple[str, ...] = ()
    if "," in _ot:
        _ot_filter = tuple(
            s.strip() for s in _ot.split(",") if s.strip()
        )
        _native = "all"  # let PoE discover all from obs, then we filter
    else:
        _native = _ot
    if cfg.world_model_learner is None:
        cfg.world_model_learner = OmegaConf.create({"obj_type": _native})
    else:
        cfg.world_model_learner.obj_type = _native

    choose_provider(str(cfg.provider))

    from classes.helper import (
        Constants,
        ObjListWithMemory,
        StateMemory,
        StateTransitionTriplet,
        set_global_constants,
    )
    from learners.world_model_learner import PoEWorldLearner

    set_global_constants(cfg.task)

    obs_rel = f"saved_data/obs_{obs_dataset_key}.pickle"
    obs_path = os.path.join(poe_root, obs_rel)
    if not os.path.isfile(obs_path):
        raise FileNotFoundError(
            "找不到 PoE 训练用观测 pickle。\n"
            f"  期望路径（相对 poe-world 根目录）: {obs_rel}\n"
            f"  绝对路径: {obs_path}\n"
            "无需在 mindstudio 下建 saved_data；文件应在 poe-world 仓库里。"
            "若文件名不同，请修改 --poe-obs-dataset-key（对应 obs_<key>.pickle）。"
        )
    try:
        import dill as pickle_mod
    except ImportError:
        import pickle as pickle_mod  # type: ignore[no-redef]

    with open(obs_path, "rb") as f:
        observations, actions, game_states = pickle_mod.load(f)

    if len(observations) < 2 or len(actions) < 1:
        raise RuntimeError(
            f"观测数据集过短: {obs_dataset_key} len(obs)={len(observations)}"
        )
    mem_in = StateMemory(Constants.MEMORY_LENGTH)
    mem_out = StateMemory(Constants.MEMORY_LENGTH)
    in_wm = ObjListWithMemory(observations[0], mem_in)
    out_wm = ObjListWithMemory(observations[1], mem_out)
    triplet = StateTransitionTriplet(
        in_wm,
        actions[0],
        out_wm,
        input_game_state=game_states[0],
        output_game_state=game_states[1],
    )

    learner = PoEWorldLearner(cfg)

    if _ot_filter:
        import types as _types

        _keep_set = set(_ot_filter)
        _original_unbound = type(learner)._all_obj_types_in_obs

        def _filtered_all_obj_types_in_obs(self_, observations):
            full_types, full_flags = _original_unbound(self_, observations)
            kept_pairs = [
                (t, f) for t, f in zip(full_types, full_flags) if t in _keep_set
            ]
            missing = [t for t in _ot_filter if t not in full_types]
            log.info(
                "poe wm: filtering obj_types to %s (observed=%s, kept=%s, missing=%s)",
                list(_ot_filter),
                full_types,
                [t for t, _ in kept_pairs],
                missing,
            )
            if not kept_pairs:
                raise RuntimeError(
                    f"poe wm: obj_type filter {list(_ot_filter)} matched 0 observed "
                    f"types (observation has {full_types})"
                )
            return [t for t, _ in kept_pairs], [f for _, f in kept_pairs]

        learner._all_obj_types_in_obs = _types.MethodType(
            _filtered_all_obj_types_in_obs, learner
        )

    world_model = learner.synthesize_world_model([triplet])
    world_model.clear_cache()

    log.info(
        "poe wm loaded checkpoint_folder=%s obs_key=%s det=%s obj_type=%s",
        checkpoint_folder,
        obs_dataset_key,
        det_world_model,
        _ot,
    )
    return world_model, cfg, learner
