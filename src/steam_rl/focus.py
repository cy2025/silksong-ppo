from __future__ import annotations

import time
from typing import Any

from steam_rl.controller import build_controller
from steam_rl.win32_window import find_windows_by_title
from steam_rl.win32_window import focus_window
from steam_rl.win32_window import parse_hwnd


def focus_game_window(config: dict[str, Any]) -> str:
    game_config = config.get("game", {})
    settle_seconds = float(game_config.get("focus_settle_seconds", 0.2))
    window_id = str(game_config.get("window_id") or "").strip()

    if window_id:
        try:
            hwnd = parse_hwnd(window_id)
            focus_window(hwnd, settle_seconds)
            return str(hwnd)
        except (OSError, RuntimeError, ValueError):
            pass

    title = str(game_config.get("window_title", "")).strip()
    matches = find_windows_by_title(title)
    if not matches:
        raise RuntimeError(f"No visible window matched game.window_title: {title}")

    exact_title = title.casefold()
    exact_matches = [item for item in matches if item.title.casefold() == exact_title]
    selected = exact_matches[0] if exact_matches else matches[0]
    focus_window(selected.hwnd, settle_seconds)
    return str(selected.hwnd)


def resume_game_window(config: dict[str, Any]) -> str:
    window_id = focus_game_window(config)
    game_config = config.get("game", {})
    resume_key = str(game_config.get("resume_key", "Escape")).strip()
    if resume_key:
        build_controller(config).perform([resume_key], 0.05)
        time.sleep(float(game_config.get("resume_settle_seconds", 0.5)))
    return window_id
