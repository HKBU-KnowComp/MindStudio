#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Precompute REAL ALE K-frame branch lookahead and save to disk.

Step 5 (eval_offline_planning_nsp_report.py) can load the cache with
``--use-predefined-cache`` so only WM rollouts run per model/run.

Default limits (eval timesteps t=0..limit-1, horizon K):
  montezumarevenge: 200
  alien / assault / skiing: 100

Both predefined and random1000 session sources are cached (first N steps).

Usage:
  python3 scripts/generate_real_lookahead_cache.py
  python3 scripts/generate_real_lookahead_cache.py --game assault --force
  python3 scripts/generate_real_lookahead_cache.py --source predefined
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.real_lookahead_cache import (
    DATA_SOURCE_DIRS,
    DEFAULT_CACHE_LIMITS,
    generate_for_game_source,
)

GAMES = ("alien", "assault", "skiing", "montezumarevenge")
DEFAULT_SOURCES = tuple(DATA_SOURCE_DIRS.keys())


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate REAL branch lookahead cache")
    parser.add_argument(
        "--game",
        nargs="+",
        default=list(GAMES),
        help=f"games (default: {' '.join(GAMES)})",
    )
    parser.add_argument(
        "--source",
        nargs="+",
        default=list(DEFAULT_SOURCES),
        choices=list(DEFAULT_SOURCES),
        help="session data sources to cache (default: predefined random1000)",
    )
    parser.add_argument("--level", default="default", help="level id (default: default)")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="override per-game step limit (default: montezuma 200, others 100)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing cache files")
    args = parser.parse_args()

    prog = logging.getLogger("gen_real_cache")
    prog.setLevel(logging.ERROR)

    for game in args.game:
        lim = args.limit if args.limit is not None else DEFAULT_CACHE_LIMITS.get(game, 100)
        for src in args.source:
            try:
                generate_for_game_source(
                    game,
                    src,
                    level_id=args.level,
                    limit=lim,
                    force=args.force,
                    prog=prog,
                )
            except Exception as ex:
                print(f"[error] {game} {src}: {ex}", flush=True)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
