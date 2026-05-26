"""
对 PoE WorldModel 做链式 step（与 ImaginedAtariEnv.step 一致：sample_next_scene）。
"""

from __future__ import annotations

from typing import Any, List

import logging

log = logging.getLogger(__name__)


def rollout_actions_on_obj_list(
    world_model: Any,
    obj_list: Any,
    actions: List[str],
    *,
    memory: Any = None,
    det: bool = True,
) -> Any:
    """从 obj_list 起依次执行 actions，每步用 world_model.sample_next_scene；返回最终 ObjList。

    PoE 的 MoE 在非 precompute 路径下要求传入 ``StateMemory``；为 ``None`` 时按
    ``ImaginedAtariEnv.step`` 同款：新建空 memory，每步先 ``sample_next_scene`` 再
    ``add_obj_list_and_action``。
    """
    from classes.helper import Constants, StateMemory

    st = obj_list.deepcopy()
    mem = memory if memory is not None else StateMemory(Constants.MEMORY_LENGTH)
    for a in actions:
        old = st
        st = world_model.sample_next_scene(old, a, memory=mem, det=det)
        mem.add_obj_list_and_action(old, a)
        if not st or not getattr(st, "objs", None):
            log.warning("poe sample_next_scene 返回空 ObjList（约束未满足？） action=%s", a)
            break
    return st
