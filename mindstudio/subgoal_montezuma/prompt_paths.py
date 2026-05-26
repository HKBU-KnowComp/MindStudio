from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from mindstudio.subgoal_montezuma._bootstrap import repo_root
from mindstudio.subgoal_montezuma.game_metrics import is_montezuma_game, normalize_game_key


def _mindstudio_pkg_dir() -> str:
    return str(Path(__file__).resolve().parent.parent)


def _prompt_assets_language_subdir(language: str) -> str:
    return "prompts-en" if str(language).lower() == "en" else "prompts"


def prompts_assets_directory(language: str) -> str:
    return os.path.join(_mindstudio_pkg_dir(), _prompt_assets_language_subdir(language))


def games_directory() -> str:
    return os.path.join(repo_root(), "games")


def game_id_for_prompt_settings(game: str) -> str:
    """Map CLI --game to games/<id>/ directory name."""
    gk = normalize_game_key(game)
    if is_montezuma_game(gk):
        return "montezumarevenge"
    return gk


def game_prompt_settings_filename(language: str) -> str:
    return (
        "prompt_settings_en.txt"
        if str(language).lower() == "en"
        else "prompt_settings.txt"
    )


def parse_prompt_settings_file(path: str) -> Dict[str, str]:
    """Parse games/<game>/prompt_settings_*.txt [section] blocks."""
    if not os.path.isfile(path):
        return {}
    sections: Dict[str, str] = {}
    current: Optional[str] = None
    lines: list[str] = []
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
    return sections


def load_game_prompt_settings(game: str, language: str) -> Dict[str, str]:
    """Load games/<game_id>/prompt_settings_en.txt (EN) or prompt_settings.txt (ZH)."""
    game_id = game_id_for_prompt_settings(game)
    base = os.path.join(games_directory(), game_id)
    primary = os.path.join(base, game_prompt_settings_filename(language))
    if os.path.isfile(primary):
        return parse_prompt_settings_file(primary)
    fallback_en = os.path.join(base, "prompt_settings_en.txt")
    if os.path.isfile(fallback_en):
        return parse_prompt_settings_file(fallback_en)
    return {}


def parse_patch_actions_list(settings: Dict[str, str]) -> Optional[list[str]]:
    """Parse [patch_actions] comma-separated quoted strings into action names."""
    import ast

    raw = str(settings.get("patch_actions") or "").strip()
    if not raw:
        return None
    try:
        parsed = ast.literal_eval(f"({raw},)")
        out = [str(a).strip() for a in parsed if str(a).strip()]
        return out or None
    except Exception:
        return None


def build_game_plan_prompt_block(settings: Dict[str, str]) -> str:
    """Planner `current_plan` / template body from [game_setting] (+ optional planner sections)."""
    parts: list[str] = []
    gs = str(settings.get("game_setting") or "").strip()
    if gs:
        parts.append(gs)
    pg = str(settings.get("planner_guidance") or "").strip()
    if pg:
        parts.append("[Planner tactics — follow every step]\n" + pg)
    sc = str(settings.get("planner_success_criteria") or "").strip()
    if sc:
        parts.append("[Success criteria]\n" + sc)
    mw = str(settings.get("maze_walls") or "").strip()
    if mw:
        parts.append("[Maze walls — pixel-precise wall rectangles (x, y, w, h)]\n" + mw)
    return "\n\n".join(parts).strip()


def default_one_step_prompt_template_path(language: str) -> str:
    return os.path.join(prompts_assets_directory(language), "montezuma_llm_one_step_plan_v3.txt")


def default_generic_one_step_prompt_template_path(language: str) -> str:
    return os.path.join(prompts_assets_directory(language), "generic_llm_one_step_plan_v1.txt")


def default_one_step_prompt_template_path_for_game(game: str, language: str) -> str:
    if is_montezuma_game(normalize_game_key(game)):
        return default_one_step_prompt_template_path(language)
    return default_generic_one_step_prompt_template_path(language)


def default_subgoal_spec_prompt_template_path(language: str) -> str:
    return os.path.join(
        prompts_assets_directory(language),
        "montezuma_subgoal_completion_spec_init_v1.txt",
    )
