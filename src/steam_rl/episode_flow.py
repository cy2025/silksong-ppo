from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from steam_rl.capture import ScreenCapture
from steam_rl.config import load_config
from steam_rl.controller import Controller
from steam_rl.controller import build_controller
from steam_rl.focus import focus_game_window
from steam_rl.reward import Rewarder


class FlowTimeoutError(RuntimeError):
    pass


class EpisodeFlow:
    def __init__(self, config: dict[str, Any], controller: Controller, capture: ScreenCapture) -> None:
        self.config = config
        self.controller = controller
        self.capture = capture
        self.flow_config = config.get("episode_flow", {})
        self.enabled = bool(self.flow_config.get("enabled", False))
        self.poll_seconds = float(self.flow_config.get("poll_seconds", 0.2))
        self.template_threshold = float(self.flow_config.get("template_threshold", 0.85))
        self.debug_dir = Path(self.flow_config.get("debug_dir", "runs/flow_debug"))
        self._template_cache: dict[str, np.ndarray] = {}
        self.rewarder = Rewarder(config)
        self.runtime_context: dict[str, Any] = {}

    def set_runtime_context(self, **context: Any) -> None:
        self.runtime_context = dict(context)

    def run_reset(self, *, force: bool = False) -> None:
        self._run_machine("episode_reset", force=force)

    def run_start(self, *, force: bool = False) -> None:
        self._run_machine("episode_start", force=force)

    def run_full_reset(self, *, force: bool = False) -> None:
        self.run_reset(force=force)
        self.run_start(force=force)

    def _run_machine(self, name: str, *, force: bool = False) -> None:
        if not force and not self.enabled:
            return

        machine = self.flow_config.get(name, {})
        if not machine.get("enabled", False) and not force:
            return
        if not self._should_run(machine):
            print(f"[flow] skip {name}")
            return

        steps = machine.get("steps", [])
        if not steps:
            return

        print(f"[flow] start {name}")
        for index, step in enumerate(steps):
            self._run_step(step, f"{name}.{index}")
        self.controller.release_all()
        print(f"[flow] done {name}")

    def _run_step(self, step: dict[str, Any], label: str) -> None:
        name = str(step.get("name", label))
        if self._should_skip(step):
            print(f"[flow] skip {name}")
            return
        if not self._should_run(step):
            print(f"[flow] skip {name}")
            return

        step_type = str(step.get("type", "tap")).casefold()
        print(f"[flow] step {name} type={step_type}")

        if step_type in {"tap", "press"}:
            self._step_tap(step)
        elif step_type == "sequence":
            for index, child in enumerate(step.get("steps", [])):
                self._run_step(child, f"{label}.{index}")
        elif step_type == "wait":
            time.sleep(float(step.get("seconds", 0.0)))
        elif step_type == "wait_until":
            self._wait_until(step["until"], self._max_seconds(step))
        elif step_type == "hold":
            self._step_hold(step)
        elif step_type == "hold_until":
            self._step_hold_until(step)
        elif step_type == "select_menu_item":
            self._step_select_menu_item(step)
        elif step_type == "release_all":
            self.controller.release_all()
        elif step_type == "debug_capture":
            self._save_debug_frame(name)
        else:
            raise ValueError(f"Unsupported episode flow step type: {step_type}")

        after_seconds = float(step.get("after_seconds", 0.0))
        if after_seconds > 0:
            time.sleep(after_seconds)

    def _step_tap(self, step: dict[str, Any]) -> None:
        keys = list(step.get("keys", []))
        hold_seconds = float(step.get("hold_seconds", self.config.get("control", {}).get("default_hold_seconds", 0.08)))
        repeat = int(step.get("repeat", 1))
        repeat_after_seconds = float(step.get("repeat_after_seconds", step.get("after_each_seconds", 0.0)))

        for index in range(repeat):
            self.controller.perform(keys, hold_seconds)
            if repeat_after_seconds > 0 and index < repeat - 1:
                time.sleep(repeat_after_seconds)

    def _step_hold(self, step: dict[str, Any]) -> None:
        keys = list(step.get("hold_keys", step.get("keys", [])))
        seconds = float(step.get("seconds", step.get("duration", 0.0)))
        release_after = bool(step.get("release_after", True))

        self.controller.set_held(keys)
        time.sleep(seconds)
        if release_after:
            self.controller.release_all()

    def _step_hold_until(self, step: dict[str, Any]) -> None:
        keys = list(step.get("hold_keys", step.get("keys", [])))
        release_after = bool(step.get("release_after", True))

        self.controller.set_held(keys)
        try:
            self._wait_until(step["until"], self._max_seconds(step))
        finally:
            if release_after:
                self.controller.release_all()

    def _step_select_menu_item(self, step: dict[str, Any]) -> None:
        target_index = int(step["target_index"])
        item_count = int(step["item_count"])
        selected_index, selected_score = self._detect_selected_menu_index(step)
        min_selected_score = float(step.get("min_selected_score", 1.0))
        if selected_score < min_selected_score:
            self._save_debug_frame(f"{step.get('name', 'select_menu_item')}_selection_failed")
            raise FlowTimeoutError(f"Failed to detect selected menu item for step: {step}")

        move_delta = target_index - selected_index
        print(
            f"[flow] menu selected={selected_index} target={target_index} "
            f"score={selected_score:.0f} delta={move_delta}"
        )
        key = str(step.get("down_key", "down")) if move_delta > 0 else str(step.get("up_key", "up"))
        hold_seconds = float(step.get("hold_seconds", self.config.get("control", {}).get("default_hold_seconds", 0.08)))
        repeat_after_seconds = float(step.get("repeat_after_seconds", 0.12))
        for index in range(abs(move_delta)):
            self.controller.perform([key], hold_seconds)
            if index < abs(move_delta) - 1 and repeat_after_seconds > 0:
                time.sleep(repeat_after_seconds)

        if abs(move_delta) > 0:
            time.sleep(float(step.get("settle_seconds", 0.2)))

    def _detect_selected_menu_index(self, step: dict[str, Any]) -> tuple[int, float]:
        item_count = int(step["item_count"])
        frame_rgb = self.capture.grab_rgb()
        crop = self._crop_region(frame_rgb, step.get("region"))
        if crop.size == 0:
            return 0, 0.0

        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        threshold = int(step.get("threshold", 170))
        max_saturation = int(step.get("max_saturation", 100))
        min_value = int(step.get("min_value", threshold))
        mask = (gray >= threshold) & (saturation <= max_saturation) & (value >= min_value)

        height, width = mask.shape[:2]
        side_band_ratio = float(step.get("side_band_ratio", 0.35))
        side_band_width = max(1, min(width // 2, int(round(width * side_band_ratio))))
        row_scores: list[float] = []
        for index in range(item_count):
            top = int(round(height * index / item_count))
            bottom = int(round(height * (index + 1) / item_count))
            slot = mask[top:bottom, :]
            side_mask = np.concatenate((slot[:, :side_band_width], slot[:, width - side_band_width :]), axis=1)
            row_scores.append(float(np.sum(side_mask)))

        selected_index = int(np.argmax(row_scores))
        return selected_index, row_scores[selected_index]

    def _wait_until(self, condition: dict[str, Any], max_seconds: float) -> None:
        started = time.monotonic()
        stable_started: float | None = None
        stable_seconds = float(condition.get("stable_seconds", 0.0))

        while True:
            if self._condition_met(condition):
                if stable_seconds <= 0:
                    return
                stable_started = stable_started or time.monotonic()
                if time.monotonic() - stable_started >= stable_seconds:
                    return
            else:
                stable_started = None

            if time.monotonic() - started >= max_seconds:
                self._save_debug_frame("timeout")
                raise FlowTimeoutError(f"Timed out waiting for condition: {condition}")

            time.sleep(float(condition.get("poll_seconds", self.poll_seconds)))

    def _condition_met(self, condition: dict[str, Any]) -> bool:
        condition_type = str(condition.get("type", "template")).casefold()
        if condition_type == "template":
            return self._match_template(condition)
        if condition_type == "template_absent":
            return not self._match_template(condition)
        if condition_type == "any_template":
            return any(self._match_template(item) for item in condition.get("templates", []))
        if condition_type == "all_templates":
            return all(self._match_template(item) for item in condition.get("templates", []))
        if condition_type == "bright_pixels":
            return self._bright_pixels(condition)
        if condition_type == "reward_signal":
            return self._reward_signal(condition)
        if condition_type == "context":
            return self._context_matches(condition)
        if condition_type == "seconds":
            time.sleep(float(condition.get("seconds", 0.0)))
            return True
        raise ValueError(f"Unsupported condition type: {condition_type}")

    def _match_template(self, condition: dict[str, Any]) -> bool:
        template_path = str(condition["path"])
        template = self._load_template(template_path)
        frame_rgb = self.capture.grab_rgb()
        search_image = self._crop_region(frame_rgb, condition.get("region"))
        search_gray = cv2.cvtColor(search_image, cv2.COLOR_RGB2GRAY)
        if search_gray.shape[0] < template.shape[0] or search_gray.shape[1] < template.shape[1]:
            return False

        result = cv2.matchTemplate(search_gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_value, _, _ = cv2.minMaxLoc(result)
        threshold = float(condition.get("threshold", self.template_threshold))
        return bool(max_value >= threshold)

    def _load_template(self, template_path: str) -> np.ndarray:
        if template_path in self._template_cache:
            return self._template_cache[template_path]

        path = Path(template_path)
        if not path.exists():
            raise FileNotFoundError(f"Episode flow template does not exist: {path}")
        template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise ValueError(f"Failed to read episode flow template: {path}")

        self._template_cache[template_path] = template
        return template

    def _crop_region(self, frame_rgb: np.ndarray, region: dict[str, Any] | None) -> np.ndarray:
        if not region:
            return frame_rgb

        frame_height, frame_width = frame_rgb.shape[:2]
        if {"left", "top", "width", "height"}.issubset(region):
            left = int(region["left"])
            top = int(region["top"])
            right = left + int(region["width"])
            bottom = top + int(region["height"])
        else:
            left = int(round(frame_width * float(region.get("left_ratio", 0.0))))
            right = int(round(frame_width * float(region.get("right_ratio", 1.0))))
            top = int(round(frame_height * float(region.get("top_ratio", 0.0))))
            bottom = int(round(frame_height * float(region.get("bottom_ratio", 1.0))))

        left = max(0, min(frame_width - 1, left))
        right = max(left + 1, min(frame_width, right))
        top = max(0, min(frame_height - 1, top))
        bottom = max(top + 1, min(frame_height, bottom))
        return frame_rgb[top:bottom, left:right]

    def _bright_pixels(self, condition: dict[str, Any]) -> bool:
        frame_rgb = self.capture.grab_rgb()
        crop = self._crop_region(frame_rgb, condition.get("region"))
        if crop.size == 0:
            return False

        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        threshold = int(condition.get("threshold", 180))
        max_saturation = int(condition.get("max_saturation", 90))
        min_value = int(condition.get("min_value", threshold))
        min_area = int(condition.get("min_area", 1))
        mask = (gray >= threshold) & (saturation <= max_saturation) & (value >= min_value)
        return bool(int(np.sum(mask)) >= min_area)

    def _reward_signal(self, condition: dict[str, Any]) -> bool:
        frame_rgb = self.capture.grab_rgb()
        signal = str(condition.get("signal", "training_start")).casefold()
        expected_visible = bool(condition.get("visible", True))
        if signal == "training_start":
            visible = self.rewarder.is_training_started(frame_rgb)
        elif signal == "player_health":
            visible = self.rewarder.player_health.detect(frame_rgb).visible
        elif signal == "boss_health":
            visible = self.rewarder.boss_health.detect(frame_rgb).visible
        else:
            raise ValueError(f"Unsupported episode flow reward_signal: {signal}")
        return bool(visible) is expected_visible

    def _context_matches(self, condition: dict[str, Any]) -> bool:
        key = str(condition["key"])
        actual = self.runtime_context.get(key)
        if "equals" in condition:
            return actual == condition["equals"]
        if "not_equals" in condition:
            return actual != condition["not_equals"]
        if "in" in condition:
            return actual in condition["in"]
        if "exists" in condition:
            return (actual is not None) is bool(condition["exists"])
        return bool(actual)

    def _should_skip(self, step: dict[str, Any]) -> bool:
        condition = step.get("skip_if")
        return bool(condition and self._condition_met(condition))

    def _should_run(self, step: dict[str, Any]) -> bool:
        condition = step.get("run_if")
        return bool(self._condition_met(condition)) if condition else True

    def _max_seconds(self, step: dict[str, Any]) -> float:
        return float(step.get("max_seconds", self.flow_config.get("default_timeout_seconds", 30.0)))

    def _save_debug_frame(self, label: str) -> None:
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        safe_label = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in label)
        out_path = self.debug_dir / f"{int(time.time())}_{safe_label}.png"
        frame_rgb = self.capture.grab_rgb()
        cv2.imwrite(str(out_path), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        print(f"[flow] saved debug frame {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run configured episode start/reset flow scripts.")
    parser.add_argument("flow", choices=["start", "reset", "full"], help="Flow state machine to run.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before running the flow.")
    parser.add_argument("--force", action="store_true", help="Run even when episode_flow.enabled or the selected machine is false.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.focus:
        focus_game_window(config)

    controller = build_controller(config)
    capture = ScreenCapture(config)
    flow = EpisodeFlow(config, controller, capture)
    try:
        if args.flow == "start":
            flow.run_start(force=args.force)
        elif args.flow == "reset":
            flow.run_reset(force=args.force)
        else:
            flow.run_full_reset(force=args.force)
    finally:
        controller.release_all()
        capture.close()


if __name__ == "__main__":
    main()
