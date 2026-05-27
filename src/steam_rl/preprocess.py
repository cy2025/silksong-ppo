from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np


class FramePreprocessor:
    def __init__(self, config: dict[str, Any]) -> None:
        obs_config = config.get("observation", {})
        self.width = int(obs_config.get("width", 84))
        self.height = int(obs_config.get("height", 84))
        self.grayscale = bool(obs_config.get("grayscale", True))
        self.frame_stack = int(obs_config.get("frame_stack", 4))
        self.frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)

    @property
    def shape(self) -> tuple[int, int, int]:
        channels = 1 if self.grayscale else 3
        return (channels * self.frame_stack, self.height, self.width)

    def reset(self, frame_rgb: np.ndarray) -> np.ndarray:
        processed = self._process_single(frame_rgb)
        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(processed)
        return self._stack()

    def update(self, frame_rgb: np.ndarray) -> np.ndarray:
        self.frames.append(self._process_single(frame_rgb))
        return self._stack()

    def _process_single(self, frame_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame_rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if self.grayscale:
            gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
            return gray[None, :, :].astype(np.uint8)
        return np.transpose(resized, (2, 0, 1)).astype(np.uint8)

    def _stack(self) -> np.ndarray:
        if not self.frames:
            raise RuntimeError("Frame stack is empty. Call reset() before update().")
        return np.concatenate(list(self.frames), axis=0).astype(np.uint8)
