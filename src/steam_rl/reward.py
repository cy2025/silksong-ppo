from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class RewardResult:
    reward: float
    terminated: bool
    outcome: str | None
    info: dict[str, Any]


@dataclass(frozen=True)
class RegionSignal:
    visible: bool
    score: float
    component_count: int
    red_area: int = 0
    value: int | None = None


class Rewarder:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        reward_config = config.get("reward", {})
        control_config = config.get("control", {})

        self.game_speed = float(reward_config.get("game_speed", 1.0))
        self.target_step_seconds = float(control_config.get("target_step_seconds", 0.1))
        self.survival_reward_per_game_second = float(
            reward_config.get("survival_reward_per_game_second", reward_config.get("living_reward", 0.0))
        )
        self.boss_damage_total_reward = float(reward_config.get("boss_damage_total_reward", 0.0))
        self.hit_event_reward = float(reward_config.get("hit_event_reward", 0.0))
        self.player_damage_penalty_per_health = float(reward_config.get("player_damage_penalty_per_health", 0.0))
        self.boss_kill_reward = float(reward_config.get("boss_kill_reward", 0.0))
        self.player_death_penalty = float(
            reward_config.get("player_death_penalty", reward_config.get("terminal_penalty", 0.0))
        )
        self.timeout_penalty = float(reward_config.get("timeout_penalty", 0.0))

        self.whiff_grace_game_seconds = float(reward_config.get("whiff_grace_game_seconds", 0.4))
        self.whiff_actions = set(reward_config.get("whiff_actions", ["attack", "tool", "skill"]))
        self.whiff_penalties = {
            "attack": float(reward_config.get("attack_whiff_penalty", 0.0)),
            "tool": float(reward_config.get("tool_whiff_penalty", 0.0)),
            "skill": float(reward_config.get("skill_whiff_penalty", 0.0)),
        }

        self.training_start_config = reward_config.get("training_start", {})
        self.player_health_config = reward_config.get("player_health", {})
        self.boss_health_config = reward_config.get("boss_health", {})
        self.red_damage_config = reward_config.get("red_damage", {})
        self.episode_end_config = reward_config.get("episode_end", {})

        self.player_health = _RegionSignalDetector(
            self.player_health_config,
            default_region={"left_ratio": 0.0, "right_ratio": 0.38, "top_ratio": 0.0, "bottom_ratio": 0.22},
            default_mode="bright_pixels",
        )
        self.boss_health = _RegionSignalDetector(
            self.boss_health_config,
            default_region={"left_ratio": 0.35, "right_ratio": 0.65, "top_ratio": 0.78, "bottom_ratio": 0.95},
            default_mode="bright_pixels",
        )
        self.red_damage = _RedDamageDetector(
            self.red_damage_config,
            default_region={"left_ratio": 0.12, "right_ratio": 0.88, "top_ratio": 0.15, "bottom_ratio": 0.88},
        )

        template_path = reward_config.get("game_over_template")
        self.template_threshold = float(reward_config.get("game_over_threshold", 0.90))
        self.template_region = reward_config.get("game_over_region")
        self.template = self._load_template(template_path)

        self.step_count = 0
        self.prev_player_health: RegionSignal | None = None
        self.prev_boss_health: RegionSignal | None = None
        self.initial_boss_score: float | None = None
        self.boss_seen = False
        self.red_damage_active = False
        self.pending_whiffs: list[dict[str, Any]] = []

    def reset(self, frame_rgb: np.ndarray) -> None:
        self.step_count = 0
        self.prev_player_health = self.player_health.detect(frame_rgb)
        self.prev_boss_health = self.boss_health.detect(frame_rgb)
        self.initial_boss_score = self.prev_boss_health.score if self.prev_boss_health.visible else None
        self.boss_seen = bool(self.prev_boss_health.visible)
        self.red_damage_active = self._detect_red_damage(frame_rgb, self.prev_boss_health).visible
        self.pending_whiffs.clear()

    def is_training_started(self, frame_rgb: np.ndarray) -> bool:
        if not bool(self.training_start_config.get("enabled", False)):
            return True

        start_signal = str(self.training_start_config.get("signal", "player_health")).casefold()
        if start_signal == "player_health":
            return self.player_health.detect(frame_rgb).visible
        if start_signal == "boss_health":
            return self.boss_health.detect(frame_rgb).visible
        if start_signal == "both":
            return self.player_health.detect(frame_rgb).visible and self.boss_health.detect(frame_rgb).visible
        raise ValueError(f"Unsupported reward.training_start.signal: {start_signal}")

    def evaluate(
        self,
        frame_rgb: np.ndarray,
        action_config: dict[str, Any],
        *,
        truncated: bool = False,
    ) -> RewardResult:
        self.step_count += 1
        reward = self.survival_reward_per_game_second * self.target_step_seconds * self.game_speed
        reward_terms: dict[str, float] = {}
        if reward:
            reward_terms["survival"] = reward

        player_health = self.player_health.detect(frame_rgb)
        boss_health = self.boss_health.detect(frame_rgb)
        red_damage = self._detect_red_damage(frame_rgb, boss_health)
        if boss_health.visible:
            self.boss_seen = True
            if self.initial_boss_score is None or self.initial_boss_score <= 0:
                self.initial_boss_score = boss_health.score

        boss_damage_happened = False
        boss_damage_reward = self._boss_damage_reward(boss_health)
        if boss_damage_reward:
            reward += boss_damage_reward
            reward_terms["boss_damage"] = boss_damage_reward
            boss_damage_happened = True

        hit_event = red_damage.visible and not self.red_damage_active
        self.red_damage_active = red_damage.visible
        if hit_event and self.hit_event_reward:
            reward += self.hit_event_reward
            reward_terms["hit_event"] = self.hit_event_reward
            boss_damage_happened = True

        player_damage_penalty = self._player_damage_penalty(player_health)
        if player_damage_penalty:
            reward += player_damage_penalty
            reward_terms["player_damage"] = player_damage_penalty

        self._register_pending_whiff(action_config)
        whiff_penalty = self._resolve_pending_whiffs(boss_damage_happened)
        if whiff_penalty:
            reward += whiff_penalty
            reward_terms["whiff"] = whiff_penalty

        outcome: str | None = None
        terminated = False
        boss_dead = self._boss_dead(boss_health)
        player_dead = self._player_dead(player_health) or self.is_terminated(frame_rgb)
        if boss_dead:
            outcome = "boss_killed"
            terminated = True
            reward += self.boss_kill_reward
            reward_terms["boss_kill"] = self.boss_kill_reward
        elif player_dead:
            outcome = "player_dead"
            terminated = True
            reward += self.player_death_penalty
            reward_terms["player_death"] = self.player_death_penalty
        elif truncated:
            outcome = "timeout"
            reward += self.timeout_penalty
            reward_terms["timeout"] = self.timeout_penalty

        info = {
            "reward_terms": reward_terms,
            "outcome": outcome,
            "player_health": self._signal_info(player_health),
            "boss_health": self._signal_info(boss_health),
            "red_damage": self._signal_info(red_damage),
            "pending_whiffs": len(self.pending_whiffs),
            "boss_damage_happened": boss_damage_happened,
            "episode_flags": {
                "training_started": self.is_training_started(frame_rgb),
                "boss_dead": boss_dead,
                "player_dead": player_dead,
            },
            "detectors": {
                "boss_digit_templates": self.boss_health.digit_template_count,
                "player_digit_templates": self.player_health.digit_template_count,
            },
        }

        self.prev_player_health = player_health
        self.prev_boss_health = boss_health
        return RewardResult(float(reward), terminated, outcome, info)

    def is_terminated(self, frame_rgb: np.ndarray) -> bool:
        if self.template is None:
            return False

        search_image = self._crop_region(frame_rgb, self.template_region)
        search_gray = cv2.cvtColor(search_image, cv2.COLOR_RGB2GRAY)
        if search_gray.shape[0] < self.template.shape[0] or search_gray.shape[1] < self.template.shape[1]:
            return False

        result = cv2.matchTemplate(search_gray, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_value, _, _ = cv2.minMaxLoc(result)
        return bool(max_value >= self.template_threshold)

    def _boss_damage_reward(self, boss_health: RegionSignal) -> float:
        if self.prev_boss_health is None or not self.prev_boss_health.visible or not boss_health.visible:
            return 0.0

        if self.prev_boss_health.value is not None and boss_health.value is not None:
            hp_delta = max(0, self.prev_boss_health.value - boss_health.value)
            boss_max_hp = float(self.boss_health_config.get("max_hp") or self.prev_boss_health.value or 1.0)
            return self.boss_damage_total_reward * hp_delta / max(1.0, boss_max_hp)

        threshold = float(self.boss_health_config.get("damage_score_delta_threshold", 0.0))
        score_delta = self.prev_boss_health.score - boss_health.score
        if score_delta <= threshold:
            return 0.0

        initial_score = self.initial_boss_score or self.prev_boss_health.score or 1.0
        return self.boss_damage_total_reward * score_delta / max(1.0, initial_score)

    def _detect_red_damage(self, frame_rgb: np.ndarray, boss_health: RegionSignal) -> RegionSignal:
        red_damage = self.red_damage.detect(frame_rgb)
        if bool(self.red_damage_config.get("requires_boss_health_visible", False)) and not boss_health.visible:
            return RegionSignal(False, 0.0, 0, red_area=0)
        return red_damage

    def _player_damage_penalty(self, player_health: RegionSignal) -> float:
        if self.prev_player_health is None or not self.prev_player_health.visible or not player_health.visible:
            return 0.0

        score_delta = self.prev_player_health.score - player_health.score
        threshold = float(self.player_health_config.get("damage_score_delta_threshold", 0.0))
        if score_delta <= threshold:
            return 0.0

        unit_score = float(self.player_health_config.get("health_unit_score", threshold or max(score_delta, 1.0)))
        health_lost = max(1.0, score_delta / max(1.0, unit_score))
        return self.player_damage_penalty_per_health * health_lost

    def _boss_dead(self, boss_health: RegionSignal) -> bool:
        if not bool(self.episode_end_config.get("enabled", True)):
            return False
        if not self.boss_seen:
            return False
        if boss_health.value is not None:
            return boss_health.value <= int(self.boss_health_config.get("dead_value", 0))
        if bool(self.boss_health_config.get("require_digit_value_for_death", False)):
            return False
        if bool(self.boss_health_config.get("dead_when_missing_after_seen", False)) and not boss_health.visible:
            return True
        if not boss_health.visible:
            return False
        if not bool(self.boss_health_config.get("visual_zero_enabled", True)):
            return False
        zero_threshold = float(self.boss_health_config.get("zero_score_threshold", 0.0))
        return boss_health.score <= zero_threshold

    def _player_dead(self, player_health: RegionSignal) -> bool:
        if not bool(self.episode_end_config.get("enabled", True)):
            return False
        if player_health.value is not None:
            return player_health.value <= int(self.player_health_config.get("dead_value", 0))
        if bool(self.player_health_config.get("dead_when_missing_after_seen", False)) and not player_health.visible:
            return True
        if not bool(self.player_health_config.get("visual_zero_enabled", True)):
            return False
        zero_threshold = float(self.player_health_config.get("zero_score_threshold", 0.0))
        return self.prev_player_health is not None and self.prev_player_health.visible and player_health.score <= zero_threshold

    def _register_pending_whiff(self, action_config: dict[str, Any]) -> None:
        action_name = str(action_config.get("name", ""))
        action_type = self._offensive_action_type(action_name)
        if not action_type:
            return

        game_seconds_per_step = max(1e-6, self.target_step_seconds * self.game_speed)
        grace_steps = max(1, int(round(self.whiff_grace_game_seconds / game_seconds_per_step)))
        self.pending_whiffs.append(
            {
                "expires_at": self.step_count + grace_steps,
                "penalty": self.whiff_penalties.get(action_type, 0.0),
                "action_type": action_type,
            }
        )

    def _resolve_pending_whiffs(self, boss_damage_happened: bool) -> float:
        if boss_damage_happened:
            self.pending_whiffs.clear()
            return 0.0

        penalty = 0.0
        still_pending: list[dict[str, Any]] = []
        for item in self.pending_whiffs:
            if self.step_count >= int(item["expires_at"]):
                penalty += float(item["penalty"])
            else:
                still_pending.append(item)
        self.pending_whiffs = still_pending
        return penalty

    def _offensive_action_type(self, action_name: str) -> str | None:
        for action_type in self.whiff_actions:
            token = str(action_type)
            if action_name == token or action_name.endswith(f"_{token}") or f"_{token}_" in action_name:
                return token
        return None

    def _load_template(self, template_path: str | None) -> np.ndarray | None:
        if not template_path:
            return None

        path = Path(template_path)
        if not path.exists():
            raise FileNotFoundError(f"game_over_template does not exist: {path}")

        template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise ValueError(f"Failed to read game_over_template: {path}")
        return template

    @staticmethod
    def _signal_info(signal: RegionSignal) -> dict[str, Any]:
        return {
            "visible": signal.visible,
            "score": signal.score,
            "component_count": signal.component_count,
            "red_area": signal.red_area,
            "value": signal.value,
        }

    @staticmethod
    def _crop_region(frame_rgb: np.ndarray, region: dict[str, Any] | None) -> np.ndarray:
        if not region:
            return frame_rgb
        left, top, right, bottom = _region_to_pixels(frame_rgb.shape, region)
        return frame_rgb[top:bottom, left:right]


class _RegionSignalDetector:
    def __init__(self, config: dict[str, Any], *, default_region: dict[str, Any], default_mode: str) -> None:
        self.config = config
        self.enabled = bool(config.get("enabled", True))
        self.region = config.get("region", default_region)
        self.mode = str(config.get("mode", default_mode)).casefold()
        self.visible_score_threshold = float(config.get("visible_score_threshold", 1.0))
        self.threshold = int(config.get("threshold", 150))
        self.max_saturation = int(config.get("max_saturation", 130))
        self.min_component_area = int(config.get("min_component_area", 12))
        self.max_component_area_ratio = float(config.get("max_component_area_ratio", 0.35))
        self.bar_row_fill_threshold = float(config.get("bar_row_fill_threshold", 0.25))
        self.icon_column_min_pixels = int(config.get("icon_column_min_pixels", 8))
        self.icon_gap_pixels = int(config.get("icon_gap_pixels", 10))
        self.icon_min_width = int(config.get("icon_min_width", 8))
        self.icon_max_width = int(config.get("icon_max_width", 80))
        self.slot_count = int(config.get("slot_count", 0))
        self.slot_min_pixels = int(config.get("slot_min_pixels", self.min_component_area))
        self.slot_min_width = int(config.get("slot_min_width", 8))
        self.slot_min_height = int(config.get("slot_min_height", 12))
        self.slot_inner_margin_ratio = float(config.get("slot_inner_margin_ratio", 0.0))
        self.digit_region = config.get("digit_region")
        self.digit_reader = _DigitTemplateReader(config.get("digit_template_dir"), config) if config.get("digit_template_dir") else None
        self.digit_template_count = len(self.digit_reader.templates) if self.digit_reader else 0

    def detect(self, frame_rgb: np.ndarray) -> RegionSignal:
        if not self.enabled:
            return RegionSignal(True, 0.0, 0)

        crop = Rewarder._crop_region(frame_rgb, self.region)
        if crop.size == 0:
            return RegionSignal(False, 0.0, 0)

        mask = self._bright_mask(crop)
        score, component_count = self._score(mask, crop.shape)
        digit_crop = Rewarder._crop_region(crop, self.digit_region) if self.digit_region else crop
        value = self.digit_reader.read(digit_crop) if self.digit_reader else None
        visible = bool(score >= self.visible_score_threshold or value is not None)
        return RegionSignal(visible, float(score), int(component_count), value=value)

    def _bright_mask(self, crop_rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        mask = (gray >= self.threshold) & (saturation <= self.max_saturation)
        return mask.astype(np.uint8)

    def _score(self, mask: np.ndarray, crop_shape: tuple[int, ...]) -> tuple[float, int]:
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_area = crop_shape[0] * crop_shape[1] * self.max_component_area_ratio
        component_count = 0
        component_area = 0
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if self.min_component_area <= area <= max_area:
                component_count += 1
                component_area += area

        if self.mode == "health_slots":
            return self._health_slot_score(mask)
        if self.mode == "health_icons":
            return self._health_icon_score(mask)
        if self.mode == "horizontal_bar":
            return self._horizontal_bar_score(mask)
        if self.mode == "components":
            return float(component_count), component_count
        if self.mode == "bright_ratio":
            return float(component_area) / max(1.0, float(crop_shape[0] * crop_shape[1])), component_count
        return float(component_area), component_count

    def _horizontal_bar_score(self, mask: np.ndarray) -> tuple[float, int]:
        if mask.size == 0:
            return 0.0, 0

        width = mask.shape[1]
        row_counts = np.sum(mask > 0, axis=1)
        row_min_pixels = max(1, int(round(width * self.bar_row_fill_threshold)))
        candidate_rows = row_counts >= row_min_pixels
        if not bool(candidate_rows.any()):
            return 0.0, 0

        best_start = 0
        best_end = 0
        start: int | None = None
        for index, is_candidate in enumerate(candidate_rows):
            if is_candidate and start is None:
                start = index
            elif not is_candidate and start is not None:
                if index - start > best_end - best_start:
                    best_start, best_end = start, index
                start = None
        if start is not None and len(candidate_rows) - start > best_end - best_start:
            best_start, best_end = start, len(candidate_rows)

        bar_counts = row_counts[best_start:best_end]
        if bar_counts.size == 0:
            return 0.0, 0

        # Use a high percentile so center digits and tiny gaps do not dominate the bar estimate.
        fill_ratio = float(np.percentile(bar_counts, 90) / max(1, width))
        return fill_ratio, int(best_end - best_start)

    def _health_icon_score(self, mask: np.ndarray) -> tuple[float, int]:
        if mask.size == 0:
            return 0.0, 0

        column_counts = np.sum(mask > 0, axis=0)
        candidate_columns = column_counts >= self.icon_column_min_pixels
        if not bool(candidate_columns.any()):
            return 0.0, 0

        kernel_width = max(1, self.icon_gap_pixels + 1)
        kernel = np.ones((1, kernel_width), dtype=np.uint8)
        closed = cv2.morphologyEx(
            candidate_columns.reshape(1, -1).astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
        ).ravel() > 0

        icon_count = 0
        start: int | None = None
        for index, is_candidate in enumerate(closed):
            if is_candidate and start is None:
                start = index
            elif not is_candidate and start is not None:
                width = index - start
                if self.icon_min_width <= width <= self.icon_max_width:
                    icon_count += 1
                start = None
        if start is not None:
            width = len(closed) - start
            if self.icon_min_width <= width <= self.icon_max_width:
                icon_count += 1

        return float(icon_count), icon_count

    def _health_slot_score(self, mask: np.ndarray) -> tuple[float, int]:
        if mask.size == 0 or self.slot_count <= 0:
            return 0.0, 0

        crop_width = mask.shape[1]
        icon_count = 0
        for index in range(self.slot_count):
            start = int(round(crop_width * index / self.slot_count))
            end = int(round(crop_width * (index + 1) / self.slot_count))
            if end <= start:
                continue

            slot_width = end - start
            margin = int(round(slot_width * self.slot_inner_margin_ratio))
            inner_start = min(end, start + margin)
            inner_end = max(inner_start, end - margin)
            slot_mask = mask[:, inner_start:inner_end]
            count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(slot_mask, connectivity=8)
            has_icon = False
            for label in range(1, count):
                component_width = int(stats[label, cv2.CC_STAT_WIDTH])
                component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
                area = int(stats[label, cv2.CC_STAT_AREA])
                if (
                    area >= self.slot_min_pixels
                    and component_width >= self.slot_min_width
                    and component_height >= self.slot_min_height
                ):
                    has_icon = True
                    break
            if has_icon:
                icon_count += 1

        return float(icon_count), icon_count


class _RedDamageDetector:
    def __init__(self, config: dict[str, Any], *, default_region: dict[str, Any]) -> None:
        self.config = config
        self.enabled = bool(config.get("enabled", True))
        self.region = config.get("region", default_region)
        self.mode = str(config.get("mode", "red_area")).casefold()
        self.min_red_area_pixels = int(config.get("min_red_area_pixels", 20))
        self.min_component_area = int(config.get("min_component_area", 8))
        self.max_component_area = int(config.get("max_component_area", 10_000))
        self.min_component_width = int(config.get("min_component_width", 1))
        self.max_component_width = int(config.get("max_component_width", 10_000))
        self.min_component_height = int(config.get("min_component_height", 1))
        self.max_component_height = int(config.get("max_component_height", 10_000))
        self.max_component_fill_ratio = float(config.get("max_component_fill_ratio", 1.0))
        self.min_text_components = int(config.get("min_text_components", 1))
        self.min_saturation = int(config.get("min_saturation", 80))
        self.min_value = int(config.get("min_value", 90))
        self.hue_low_max = int(config.get("hue_low_max", 12))
        self.hue_high_min = int(config.get("hue_high_min", 168))

    def detect(self, frame_rgb: np.ndarray) -> RegionSignal:
        if not self.enabled:
            return RegionSignal(False, 0.0, 0, red_area=0)

        crop = Rewarder._crop_region(frame_rgb, self.region)
        if crop.size == 0:
            return RegionSignal(False, 0.0, 0, red_area=0)

        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        red_mask = (
            ((hue <= self.hue_low_max) | (hue >= self.hue_high_min))
            & (saturation >= self.min_saturation)
            & (value >= self.min_value)
        ).astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
        component_count = 0
        red_area = 0
        for label in range(1, count):
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_component_area:
                continue
            if self.mode == "damage_text":
                if area > self.max_component_area:
                    continue
                if not (self.min_component_width <= width <= self.max_component_width):
                    continue
                if not (self.min_component_height <= height <= self.max_component_height):
                    continue
                fill_ratio = area / max(1.0, float(width * height))
                if fill_ratio > self.max_component_fill_ratio:
                    continue
            component_count += 1
            red_area += area
        return RegionSignal(
            visible=bool(red_area >= self.min_red_area_pixels and component_count >= self.min_text_components),
            score=float(red_area),
            component_count=component_count,
            red_area=red_area,
        )


class _DigitTemplateReader:
    def __init__(self, template_dir: str, config: dict[str, Any]) -> None:
        self.templates: dict[str, np.ndarray] = {}
        self.threshold = int(config.get("digit_threshold", 215))
        self.max_saturation = int(config.get("digit_max_saturation", 120))
        self.min_component_area = int(config.get("digit_min_component_area", 6))
        self.min_component_width = int(config.get("digit_min_component_width", 2))
        self.min_component_height = int(config.get("digit_min_component_height", 6))
        self.match_threshold = float(config.get("digit_match_threshold", 0.55))
        self.strip_max_hp_suffix = bool(config.get("strip_max_hp_suffix", True))
        self.max_hp_suffix = str(config.get("max_hp", "")) if config.get("max_hp") is not None else ""
        base = Path(template_dir)
        for digit in "0123456789":
            path = base / f"{digit}.png"
            if not path.exists():
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            self.templates[digit] = binary

    def read(self, crop_rgb: np.ndarray) -> int | None:
        if not self.templates:
            return None

        hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        binary = (
            (gray >= self.threshold)
            & (hsv[:, :, 1] <= self.max_saturation)
        ).astype(np.uint8) * 255
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        boxes: list[tuple[int, int, int, int]] = []
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if area < self.min_component_area:
                continue
            if height < self.min_component_height or width < self.min_component_width:
                continue
            boxes.append((int(x), int(y), int(x + width), int(y + height)))

        if not boxes:
            return None

        digits: list[tuple[int, str]] = []
        for box in sorted(boxes, key=lambda item: item[0]):
            digit = self._match_digit(binary[box[1] : box[3], box[0] : box[2]])
            if digit is not None:
                digits.append((box[0], digit))

        if not digits:
            return None

        text = "".join(digit for _x, digit in digits)
        if self.strip_max_hp_suffix and self.max_hp_suffix and text.endswith(self.max_hp_suffix):
            current_text = text[: -len(self.max_hp_suffix)]
            if current_text:
                text = current_text
        return int(text)

    def _match_digit(self, image: np.ndarray) -> str | None:
        best_digit: str | None = None
        best_score = -1.0
        for digit, template in self.templates.items():
            resized = cv2.resize(image, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
            score = float(cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best_score = score
                best_digit = digit
        return best_digit if best_score >= self.match_threshold else None


def _region_to_pixels(frame_shape: tuple[int, ...], region: dict[str, Any]) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    if {"left", "top", "width", "height"}.issubset(region):
        left = int(region["left"])
        top = int(region["top"])
        right = left + int(region["width"])
        bottom = top + int(region["height"])
    else:
        left = int(round(width * float(region.get("left_ratio", 0.0))))
        right = int(round(width * float(region.get("right_ratio", 1.0))))
        top = int(round(height * float(region.get("top_ratio", 0.0))))
        bottom = int(round(height * float(region.get("bottom_ratio", 1.0))))

    left = max(0, min(width - 1, left))
    right = max(left + 1, min(width, right))
    top = max(0, min(height - 1, top))
    bottom = max(top + 1, min(height, bottom))
    return left, top, right, bottom
