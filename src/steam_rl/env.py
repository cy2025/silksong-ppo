from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from steam_rl.capture import ScreenCapture
from steam_rl.config import load_config
from steam_rl.controller import build_controller
from steam_rl.episode_flow import EpisodeFlow
from steam_rl.ground_detection import GroundDetection
from steam_rl.ground_detection import GroundLineDetector
from steam_rl.preprocess import FramePreprocessor
from steam_rl.reset import Resetter
from steam_rl.reward import Rewarder


class SteamGameEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, config_path: str = "configs/game.yaml") -> None:
        super().__init__()
        self.config = load_config(config_path)

        self.capture = ScreenCapture(self.config)
        self.controller = build_controller(self.config)
        self.preprocessor = FramePreprocessor(self.config)
        self.rewarder = Rewarder(self.config)
        self.resetter = Resetter(self.config, self.controller)
        self.flow = EpisodeFlow(self.config, self.controller, self.capture)
        self.ground_detector = GroundLineDetector(self.config)

        self.actions = self.config.get("actions", [])
        if not self.actions:
            raise ValueError("At least one action must be configured.")
        self.action_name_to_index = {
            str(action.get("name", index)): index for index, action in enumerate(self.actions)
        }

        control_config = self.config.get("control", {})
        mask_config = self.config.get("action_mask", {})
        reward_config = self.config.get("reward", {})
        self.action_mask_enabled = bool(mask_config.get("enabled", False))
        self.enforce_action_mask = bool(mask_config.get("enforce", True))
        self.blocked_when_ground = set(mask_config.get("blocked_when_ground", []))
        self.target_step_seconds = float(control_config.get("target_step_seconds", 0.0))
        self.default_hold_seconds = float(control_config.get("default_hold_seconds", 0.08))
        self.post_action_sleep_seconds = float(control_config.get("post_action_sleep_seconds", 0.02))
        self.max_episode_steps = int(reward_config.get("max_episode_steps", 2000))
        self.step_count = 0
        self.movement_phase = "ground"
        self.grounded = True
        self.double_jump_used = False
        self.held_action_keys: set[str] = set()
        self.last_frame_rgb: np.ndarray | None = None
        self.last_ground_detection = GroundDetection(True, None, None, 0.0, None, None, None, None)
        self.last_episode_outcome: str | None = None
        self.last_episode_truncated = False

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=self.preprocessor.shape,
            dtype=np.uint8,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0
        self.movement_phase = "ground"
        self.grounded = True
        self.double_jump_used = False
        self.held_action_keys.clear()
        self.ground_detector.reset()
        self.controller.release_all()
        if self.flow.enabled:
            self.flow.set_runtime_context(
                has_previous_episode=self.last_episode_outcome is not None,
                last_outcome=self.last_episode_outcome,
                last_episode_truncated=self.last_episode_truncated,
            )
            self.flow.run_full_reset()
        else:
            self.resetter.reset_game()
        self.last_frame_rgb = self._wait_for_training_start()
        self._refresh_ground_state(self.last_frame_rgb)
        self.rewarder.reset(self.last_frame_rgb)
        obs = self.preprocessor.reset(self.last_frame_rgb)
        return obs, {
            "step_count": self.step_count,
            "movement_phase": self.movement_phase,
            "grounded": self.grounded,
            "double_jump_used": self.double_jump_used,
            "ground_detection": self.last_ground_detection.as_info(),
            "action_mask": self.action_masks(),
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        step_started = time.monotonic()
        phase_before_action = self.movement_phase
        requested_action = int(action)
        invalid_action = False
        if self.action_mask_enabled and self.enforce_action_mask:
            mask = self.action_masks()
            if not bool(mask[requested_action]):
                invalid_action = True
                action = self.action_name_to_index.get("noop", int(np.flatnonzero(mask)[0]))

        action_config = self.actions[int(action)]
        hold_keys = action_config.get("hold_keys")
        tap_keys = list(action_config.get("tap_keys", []))
        step_seconds = float(action_config.get("step_seconds", self.default_hold_seconds))
        tap_hold_seconds = float(action_config.get("tap_hold_seconds", self.default_hold_seconds))

        if hold_keys is None:
            keys = list(action_config.get("keys", []))
            self.controller.perform(keys, step_seconds)
        else:
            target_hold_keys = list(hold_keys)
            self.controller.set_held(target_hold_keys)
            tap_only_keys = [key for key in tap_keys if key not in set(target_hold_keys)]
            if tap_only_keys:
                self.controller.perform(tap_only_keys, tap_hold_seconds)
            time.sleep(step_seconds)

        if self.post_action_sleep_seconds > 0:
            time.sleep(self.post_action_sleep_seconds)

        if self.target_step_seconds > 0:
            elapsed = time.monotonic() - step_started
            remaining = self.target_step_seconds - elapsed
            if remaining > 0:
                time.sleep(remaining)

        step_elapsed_seconds = time.monotonic() - step_started
        self.step_count += 1
        self.last_frame_rgb = self.capture.grab_rgb()
        self._update_movement_phase(action_config, self.last_frame_rgb, phase_before_action)
        obs = self.preprocessor.update(self.last_frame_rgb)

        truncated = self.step_count >= self.max_episode_steps
        reward_result = self.rewarder.evaluate(self.last_frame_rgb, action_config, truncated=truncated)
        terminated = reward_result.terminated
        reward = reward_result.reward
        if terminated or truncated:
            self.controller.release_all()
            self.last_episode_outcome = reward_result.outcome or ("timeout" if truncated else "terminated")
            self.last_episode_truncated = truncated

        info = {
            "action_name": action_config.get("name", str(action)),
            "requested_action": requested_action,
            "applied_action": int(action),
            "invalid_action": invalid_action,
            "keys": list(action_config.get("keys", [])),
            "hold_keys": list(hold_keys or []),
            "tap_keys": tap_keys,
            "step_count": self.step_count,
            "step_elapsed_seconds": step_elapsed_seconds,
            "movement_phase": self.movement_phase,
            "grounded": self.grounded,
            "double_jump_used": self.double_jump_used,
            "ground_detection": self.last_ground_detection.as_info(),
            "reward": reward_result.info,
            "action_mask": self.action_masks(),
        }
        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        mask = np.ones(len(self.actions), dtype=bool)
        if not self.action_mask_enabled:
            return mask

        if self.movement_phase == "ground":
            for action_name in self.blocked_when_ground:
                index = self.action_name_to_index.get(str(action_name))
                if index is not None:
                    mask[index] = False

        if not mask.any():
            mask[self.action_name_to_index.get("noop", 0)] = True
        return mask

    def _update_movement_phase(
        self,
        action_config: dict[str, Any],
        frame_rgb: np.ndarray,
        phase_before_action: str,
    ) -> None:
        hold_keys = set(action_config.get("hold_keys") or action_config.get("keys", []))
        tap_keys = set(action_config.get("tap_keys", []))
        jump_is_held = "jump" in hold_keys
        jump_was_held = "jump" in self.held_action_keys
        jump_pressed = (jump_is_held and not jump_was_held) or (
            "jump" in tap_keys and "jump" not in hold_keys
        )

        self._refresh_ground_state(frame_rgb)
        if self.grounded:
            self.movement_phase = "ground"
            self.double_jump_used = False
        else:
            if phase_before_action == "air_before_double_jump" and jump_pressed:
                self.double_jump_used = True
            elif phase_before_action == "air_after_double_jump":
                self.double_jump_used = True
            self.movement_phase = "air_after_double_jump" if self.double_jump_used else "air_before_double_jump"

        self.held_action_keys = hold_keys

    def _refresh_ground_state(self, frame_rgb: np.ndarray) -> None:
        self.last_ground_detection = self.ground_detector.update(frame_rgb)
        self.grounded = self.last_ground_detection.grounded
        if self.grounded:
            self.movement_phase = "ground"
            self.double_jump_used = False
        elif self.movement_phase == "ground":
            self.movement_phase = "air_before_double_jump"

    def _wait_for_training_start(self) -> np.ndarray:
        config = self.config.get("reward", {}).get("training_start", {})
        if not bool(config.get("enabled", False)):
            return self.capture.grab_rgb()

        max_seconds = float(config.get("max_seconds", 60.0))
        poll_seconds = float(config.get("poll_seconds", 0.2))
        stable_frames = max(1, int(config.get("stable_frames", 1)))
        raise_on_timeout = bool(config.get("raise_on_timeout", True))
        started = time.monotonic()
        last_frame = self.capture.grab_rgb()
        seen_frames = 0

        while True:
            if self.rewarder.is_training_started(last_frame):
                seen_frames += 1
                if seen_frames >= stable_frames:
                    return last_frame
            else:
                seen_frames = 0

            if time.monotonic() - started >= max_seconds:
                if raise_on_timeout:
                    raise TimeoutError("Timed out waiting for reward.training_start condition.")
                return last_frame

            time.sleep(poll_seconds)
            last_frame = self.capture.grab_rgb()

    def render(self) -> np.ndarray | None:
        return self.last_frame_rgb

    def close(self) -> None:
        self.controller.release_all()
        self.capture.close()
