from __future__ import annotations

import time
from typing import Any

from steam_rl.controller import Controller


class Resetter:
    def __init__(self, config: dict[str, Any], controller: Controller) -> None:
        reset_config = config.get("reset", {})
        self.controller = controller
        self.wait_before_seconds = float(reset_config.get("wait_before_seconds", 0.0))
        self.wait_after_seconds = float(reset_config.get("wait_after_seconds", 0.0))
        self.sequence = reset_config.get("sequence", [])
        self.default_hold_seconds = float(
            config.get("control", {}).get("default_hold_seconds", 0.05)
        )

    def reset_game(self) -> None:
        self.controller.release_all()
        time.sleep(self.wait_before_seconds)
        for item in self.sequence:
            keys = item.get("keys", [])
            hold_seconds = float(item.get("hold_seconds", self.default_hold_seconds))
            after_seconds = float(item.get("after_seconds", 0.0))
            self.controller.perform(keys, hold_seconds)
            time.sleep(after_seconds)
        self.controller.release_all()
        time.sleep(self.wait_after_seconds)
