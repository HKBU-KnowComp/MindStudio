#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验目录后缀：experiments/mindstudio/{game}_{suffix}/

Step 2 数据变体（Montezuma 试点，可推广到四游戏）：
  2a  compact + predefined  →  v6_predefined          （默认：changed_objects + 熵选）
  2b  compact + random      →  v6_random
  2c  full + predefined     →  v6_predefined_full     （完整 state/action/next_state 连续前缀）
  2d  compact + predefined - game setting → v6_predefined_no_setting
"""
from __future__ import annotations


def wm_exp_version_suffix(
    version: str,
    data_source: str | None = None,
    *,
    experience_format: str = "compact",
    no_game_setting: bool = False,
) -> str:
    fmt = (experience_format or "compact").strip().lower()
    if fmt not in ("compact", "full"):
        raise ValueError(f"experience_format must be compact|full, got {experience_format!r}")

    parts = [version.strip()]
    if data_source:
        parts.append(data_source.strip())
    if fmt == "full":
        parts.append("full")
    if no_game_setting:
        parts.append("no_setting")
    return "_".join(parts)


def exp_dir_for_game(repo_root: str, game: str, version_suffix: str) -> str:
    import os

    return os.path.join(repo_root, "experiments", "mindstudio", f"{game}_{version_suffix}")
