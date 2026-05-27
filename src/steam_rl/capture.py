from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import mss
import numpy as np

from steam_rl.win32_window import find_windows_by_title
from steam_rl.win32_window import get_client_info
from steam_rl.win32_window import get_window_info
from steam_rl.win32_window import parse_hwnd
from steam_rl.win32_window import set_process_dpi_aware


@dataclass(frozen=True)
class CaptureRegion:
    left: int
    top: int
    width: int
    height: int

    @classmethod
    def from_config(cls, data: dict[str, Any]) -> "CaptureRegion":
        return cls(
            left=int(data["left"]),
            top=int(data["top"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    def as_mss_monitor(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


class ScreenCapture:
    def __init__(self, config: dict[str, Any]) -> None:
        set_process_dpi_aware()
        self.config = config
        capture_config = config.get("capture", {})
        self.mode = str(capture_config.get("mode", "window")).casefold()
        self._sct = mss.mss()
        self.monitor: dict[str, int] | None = None

        if self.mode == "region":
            region_config = capture_config.get("region")
            if not region_config:
                raise ValueError("capture.region must be configured when capture.mode is 'region'.")
            self.monitor = CaptureRegion.from_config(region_config).as_mss_monitor()
        elif self.mode == "window":
            self._window_monitor()
        elif self.mode == "fullscreen":
            self.monitor = self._sct.monitors[1]
        else:
            raise ValueError(f"Unsupported capture.mode: {self.mode}")

    def grab_rgb(self) -> np.ndarray:
        monitor = self._window_monitor() if self.mode == "window" else self.monitor
        if monitor is None:
            raise RuntimeError("No capture monitor is configured.")
        frame = np.asarray(self._sct.grab(monitor))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)

    def _window_monitor(self) -> dict[str, int]:
        game_config = self.config.get("game", {})
        window_id = str(game_config.get("window_id") or "").strip()
        if window_id:
            info = get_client_info(parse_hwnd(window_id))
        else:
            title = str(game_config.get("window_title", "")).strip()
            matches = find_windows_by_title(title)
            if not matches:
                raise RuntimeError(f"No visible window matched game.window_title: {title}")
            exact_title = title.casefold()
            exact_matches = [item for item in matches if item.title.casefold() == exact_title]
            selected = exact_matches[0] if exact_matches else matches[0]
            info = get_client_info(selected.hwnd)

        if info.width <= 0 or info.height <= 0:
            raise RuntimeError(f"Invalid game window size for hwnd={info.hwnd}: {info.width}x{info.height}")

        return {
            "left": info.x,
            "top": info.y,
            "width": info.width,
            "height": info.height,
        }

    def close(self) -> None:
        self._sct.close()
