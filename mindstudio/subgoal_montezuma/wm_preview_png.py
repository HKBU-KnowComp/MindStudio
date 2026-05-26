"""Optional PNG export of exec_py pygame WM state after hypothetical rollout."""

from __future__ import annotations

import inspect
import logging
import os
from typing import Any, Callable, Dict


def save_exec_py_wm_state_to_png(
    *,
    wm_ns: Dict[str, Any],
    state: Any,
    path: str,
    prog: logging.Logger,
) -> bool:
    """
    Best-effort render of WM internal state to PNG.

    Resolution order:
    1. Callable ``render_wm_png(state, path)`` or ``render_state_png(state, path)`` in WM namespace.
    2. Otherwise ``draw``:
       - If the bound signature has no explicit parameters besides ``self`` (e.g. ``def draw(self):``),
         call ``draw()`` then save ``state.screen`` or ``pygame.display.get_surface()``.
       - Else ``draw(pygame.Surface)`` using ``SCREEN_WIDTH`` / ``SCREEN_HEIGHT`` from wm_ns
         (defaults 160×200), then save that surface.
    """
    dest_dir = os.path.dirname(os.path.abspath(path))
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)

    for key in ("render_wm_png", "render_state_png"):
        fn = wm_ns.get(key)
        if callable(fn):
            try:
                fn(state, path)
                return True
            except Exception as ex:
                prog.warning("WM %s failed path=%s err=%s; trying draw fallback", key, path, ex)
                break

    sw = int(wm_ns.get("SCREEN_WIDTH") or getattr(state, "SCREEN_WIDTH", None) or 160)
    sh = int(wm_ns.get("SCREEN_HEIGHT") or getattr(state, "SCREEN_HEIGHT", None) or 200)

    for key in ("draw_game", "draw_frame", "draw_scene"):
        fn = wm_ns.get(key)
        if callable(fn):
            try:
                import pygame

                os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
                pygame.init()
                try:
                    pygame.display.set_mode((max(1, sw), max(1, sh)))
                except Exception:
                    pass
                surf = pygame.Surface((max(1, sw), max(1, sh)))
                surf.fill((0, 0, 0))
                _orig_flip = pygame.display.flip
                pygame.display.flip = lambda: None  # type: ignore[method-assign]
                try:
                    try:
                        fn(surf, state)
                    except TypeError:
                        fn(state, surf)
                finally:
                    pygame.display.flip = _orig_flip
                pygame.image.save(surf, path)
                return True
            except Exception as ex:
                prog.warning("WM %s fallback failed path=%s err=%s", key, path, ex)
                return False

    draw_cb: Callable[..., Any] = getattr(state, "draw", None)
    if not callable(draw_cb):
        prog.warning("WM preview PNG: state has no draw() and no render_wm_png; skip %s", path)
        return False

    try:
        import pygame
    except ImportError as ex:
        prog.warning("WM preview PNG: pygame unavailable (%s); skip %s", ex, path)
        return False

    def _explicit_draw_param_count(draw: Callable[..., Any]) -> int | None:
        """Return explicit parameter count for a bound/unbound callable, or None if unknown."""
        try:
            return len(inspect.signature(draw).parameters)
        except (TypeError, ValueError):
            return None

    try:
        pygame.init()
        sw = int(wm_ns.get("SCREEN_WIDTH") or 160)
        sh = int(wm_ns.get("SCREEN_HEIGHT") or 200)
        n = _explicit_draw_param_count(draw_cb)
        if n == 0:
            draw_cb()
            screen = getattr(state, "screen", None)
            if screen is None:
                screen = pygame.display.get_surface()
            if screen is None:
                prog.warning(
                    "WM preview PNG: draw() uses no explicit surface but state has no .screen "
                    "and no display surface; skip %s",
                    path,
                )
                return False
            pygame.image.save(screen, path)
            return True

        surf = pygame.Surface((max(1, sw), max(1, sh)))
        surf.fill((0, 0, 0))
        if n is None:
            try:
                draw_cb(surf)
            except TypeError:
                draw_cb()
                screen = getattr(state, "screen", None) or pygame.display.get_surface()
                if screen is None:
                    raise
                pygame.image.save(screen, path)
                return True
        else:
            draw_cb(surf)
        pygame.image.save(surf, path)
        return True
    except Exception as ex:
        prog.warning("WM preview PNG pygame render failed path=%s err=%s", path, ex)
        return False
