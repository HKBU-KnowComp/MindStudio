# -*- coding: utf-8 -*-
"""
公共：按数据产生方式解析 session/json 与 frames 路径。
供 run_mindstudio_*.py、run_worldcoder_*.py、run_poeworld_*.py 等复用。

约定与 collect_sessions 一致：
- games/<game>/datasets/<llm_sessions|random_sessions|predefined_sessions|random1000_sessions|...>/<level>/
- 自定义目录名由 collect_sessions 的 --dataset 指定；run 脚本里用 DATA_SOURCE_TO_DIR 映射（如 random1000 → random1000_sessions）
- 其下为 session_YYYYmmdd_HHMMSS_XXX/ 子文件夹，内含 session_*.json 与可选的 frames/
"""

from __future__ import annotations

import os
import re
from typing import Optional, Tuple

# 数据产生方式 -> datasets 下文件夹名（与 collect_sessions 约定一致）
DATA_SOURCE_TO_DIR = {
    "llm": "llm_sessions",
    "llm_planner": "llm_planner_sessions",
    "random": "random_sessions",
    "predefined": "predefined_sessions",
    # 随机策略 + collect_sessions --dataset random1000_sessions 时落盘目录
    "random1000": "random1000_sessions",
}


def resolve_dataset_paths(
    gdir: str,
    data_source: str,
    level: str,
    use_frames: bool,
) -> Tuple[str, Optional[str]]:
    """
    根据数据产生方式访问 datasets 下对应文件夹，选取时间最新的一个 session 子文件夹，
    返回 (session_json_path, frame_path_or_none)。
    - 只使用该文件夹下的 json 文件，排除 last_session.json / lastsession 等。
    - 若 use_frames 为 True，则从该文件夹的 frames/ 中选取一帧（取编号最大的一帧）作为 frame_path。
    """
    dir_name = DATA_SOURCE_TO_DIR.get(data_source)
    if not dir_name:
        raise ValueError(f"不支持的 data_source: {data_source}，可选: llm, random, predefined")
    base = os.path.join(gdir, "datasets", dir_name, level)
    if not os.path.isdir(base):
        raise FileNotFoundError(f"数据集目录不存在: {base}")

    # 子文件夹（session_*），按修改时间取最新的一个
    subdirs = [
        d for d in os.listdir(base)
        if os.path.isdir(os.path.join(base, d))
    ]
    if not subdirs:
        raise FileNotFoundError(f"未找到任何 session 子文件夹: {base}")
    subdirs.sort(key=lambda d: os.path.getmtime(os.path.join(base, d)), reverse=True)
    session_dir = os.path.join(base, subdirs[0])

    # 该文件夹下的 json，排除 lastsession
    all_jsons = [
        f for f in os.listdir(session_dir)
        if f.endswith(".json") and "lastsession" not in f.lower()
    ]
    if not all_jsons:
        raise FileNotFoundError(f"未找到可用的 session json（已排除 lastsession）: {session_dir}")
    all_jsons.sort()
    session_path = os.path.join(session_dir, all_jsons[0])

    frame_path: Optional[str] = None
    if use_frames:
        frames_dir = os.path.join(session_dir, "frames")
        if os.path.isdir(frames_dir):
            frame_files = [
                f for f in os.listdir(frames_dir)
                if re.match(r"frame_\d+\.png", f, re.IGNORECASE)
            ]
            if frame_files:
                def frame_num(name: str) -> int:
                    m = re.search(r"frame_(\d+)", name, re.IGNORECASE)
                    return int(m.group(1)) if m else -1
                frame_files.sort(key=frame_num, reverse=True)
                frame_path = os.path.join(frames_dir, frame_files[0])

    return session_path, frame_path
