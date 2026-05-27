from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class GroundDetection:
    grounded: bool
    raw_grounded: bool | None
    ground_y: int | None
    ground_confidence: float
    player_box: tuple[int, int, int, int] | None
    foot_x: int | None
    foot_y: int | None
    distance_to_ground: float | None

    def as_info(self) -> dict[str, Any]:
        return {
            "grounded": self.grounded,
            "raw_grounded": self.raw_grounded,
            "ground_y": self.ground_y,
            "ground_confidence": self.ground_confidence,
            "player_box": list(self.player_box) if self.player_box else None,
            "foot_x": self.foot_x,
            "foot_y": self.foot_y,
            "distance_to_ground": self.distance_to_ground,
        }


class GroundLineDetector:
    def __init__(self, config: dict[str, Any]) -> None:
        detect_config = config.get("ground_detection", {})
        self.enabled = bool(detect_config.get("enabled", True))
        self.ground_region = detect_config.get(
            "ground_region",
            {"left_ratio": 0.05, "right_ratio": 0.95, "top_ratio": 0.62, "bottom_ratio": 0.92},
        )
        self.player_region = detect_config.get(
            "player_region",
            {"left_ratio": 0.25, "right_ratio": 0.75, "top_ratio": 0.35, "bottom_ratio": 0.92},
        )
        self.grounded_tolerance_pixels = int(detect_config.get("grounded_tolerance_pixels", 24))
        self.foot_offset_ratio = float(detect_config.get("foot_offset_ratio", 0.035))
        self.min_ground_confidence = float(detect_config.get("min_ground_confidence", 2.5))
        self.min_ground_edge_strength = float(detect_config.get("min_ground_edge_strength", 6.0))
        self.min_player_area_pixels = int(detect_config.get("min_player_area_pixels", 30))
        self.ground_line_exclusion_pixels = int(detect_config.get("ground_line_exclusion_pixels", 8))
        self.grounded_confirm_frames = int(detect_config.get("grounded_confirm_frames", 2))
        self.airborne_confirm_frames = int(detect_config.get("airborne_confirm_frames", 2))

        self._grounded: bool | None = None
        self._pending_state: bool | None = None
        self._pending_frames = 0

    def reset(self) -> None:
        self._grounded = None
        self._pending_state = None
        self._pending_frames = 0

    def update(self, frame_rgb: np.ndarray) -> GroundDetection:
        if not self.enabled:
            grounded = self._grounded if self._grounded is not None else True
            self._grounded = grounded
            return GroundDetection(grounded, None, None, 0.0, None, None, None, None)

        ground_y, ground_confidence = self._detect_ground_y(frame_rgb)
        player_box = self._detect_player_box(frame_rgb, ground_y)

        foot_x: int | None = None
        foot_y: int | None = None
        distance: float | None = None
        raw_grounded: bool | None = None

        if ground_y is not None and player_box is not None:
            left, top, right, bottom = player_box
            foot_x = (left + right) // 2
            foot_y = bottom + int(round(frame_rgb.shape[0] * self.foot_offset_ratio))
            distance = float(ground_y - foot_y)
            raw_grounded = abs(distance) <= self.grounded_tolerance_pixels

        grounded = self._apply_hysteresis(raw_grounded)
        return GroundDetection(
            grounded=grounded,
            raw_grounded=raw_grounded,
            ground_y=ground_y,
            ground_confidence=ground_confidence,
            player_box=player_box,
            foot_x=foot_x,
            foot_y=foot_y,
            distance_to_ground=distance,
        )

    def draw_debug(self, frame_rgb: np.ndarray, detection: GroundDetection) -> np.ndarray:
        image = frame_rgb.copy()
        color = (0, 220, 0) if detection.grounded else (255, 80, 80)

        if detection.ground_y is not None:
            cv2.line(image, (0, detection.ground_y), (image.shape[1] - 1, detection.ground_y), color, 2)
        if detection.player_box is not None:
            left, top, right, bottom = detection.player_box
            cv2.rectangle(image, (left, top), (right, bottom), (255, 220, 0), 2)
        if detection.foot_x is not None and detection.foot_y is not None:
            cv2.circle(image, (detection.foot_x, detection.foot_y), 5, (0, 200, 255), -1)

        text = (
            f"grounded={detection.grounded} raw={detection.raw_grounded} "
            f"dist={detection.distance_to_ground} conf={detection.ground_confidence:.2f}"
        )
        cv2.putText(image, text, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        return image

    def _apply_hysteresis(self, raw_grounded: bool | None) -> bool:
        if raw_grounded is None:
            grounded = self._grounded if self._grounded is not None else True
            self._grounded = grounded
            self._pending_state = None
            self._pending_frames = 0
            return grounded

        if self._grounded is None:
            self._grounded = raw_grounded
            self._pending_state = None
            self._pending_frames = 0
            return raw_grounded

        if raw_grounded == self._grounded:
            self._pending_state = None
            self._pending_frames = 0
            return self._grounded

        if raw_grounded != self._pending_state:
            self._pending_state = raw_grounded
            self._pending_frames = 1
        else:
            self._pending_frames += 1

        required_frames = self.grounded_confirm_frames if raw_grounded else self.airborne_confirm_frames
        if self._pending_frames >= required_frames:
            self._grounded = raw_grounded
            self._pending_state = None
            self._pending_frames = 0

        return self._grounded

    def _detect_ground_y(self, frame_rgb: np.ndarray) -> tuple[int | None, float]:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        left, top, right, bottom = self._region_to_pixels(frame_rgb.shape, self.ground_region)
        crop = gray[top:bottom, left:right]
        if crop.size == 0:
            return None, 0.0

        blurred = cv2.GaussianBlur(crop, (5, 5), 0)
        gradient = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        row_score = np.mean(np.abs(gradient), axis=1)
        row_score = cv2.GaussianBlur(row_score.reshape(-1, 1), (1, 9), 0).ravel()

        best_index = int(np.argmax(row_score))
        best_score = float(row_score[best_index])
        baseline = float(np.median(row_score)) + 1.0
        confidence = best_score / baseline

        if best_score < self.min_ground_edge_strength or confidence < self.min_ground_confidence:
            return None, confidence
        return top + best_index, confidence

    def _detect_player_box(
        self, frame_rgb: np.ndarray, ground_y: int | None
    ) -> tuple[int, int, int, int] | None:
        left, top, right, bottom = self._region_to_pixels(frame_rgb.shape, self.player_region)
        crop = frame_rgb[top:bottom, left:right]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        hue, saturation, value = cv2.split(hsv)

        white_mask = (gray > 150) & (saturation < 95)
        red_mask = (((hue < 14) | (hue > 165)) & (saturation > 55) & (value > 45))
        combined_mask = white_mask | red_mask

        if ground_y is not None:
            exclusion_start = max(0, ground_y - top - self.ground_line_exclusion_pixels)
            combined_mask[exclusion_start:, :] = False
            red_mask[exclusion_start:, :] = False

        kernel = np.ones((3, 3), dtype=np.uint8)
        combined_mask_u8 = cv2.morphologyEx(combined_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        red_mask_u8 = cv2.morphologyEx(red_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

        red_box = self._best_component_box(red_mask_u8, left, top)
        if red_box is not None:
            return self._expand_box_from_mask(frame_rgb.shape, combined_mask_u8, red_box, left, top)

        return self._best_component_box(combined_mask_u8, left, top)

    def _best_component_box(
        self, mask: np.ndarray, offset_x: int, offset_y: int
    ) -> tuple[int, int, int, int] | None:
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return None

        crop_center = np.array([mask.shape[1] * 0.5, mask.shape[0] * 0.58], dtype=np.float32)
        best_score = -1.0
        best_box: tuple[int, int, int, int] | None = None

        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if area < self.min_player_area_pixels or width <= 2 or height <= 2:
                continue
            if width > mask.shape[1] * 0.35 or height > mask.shape[0] * 0.70:
                continue

            center = np.array(centroids[label], dtype=np.float32)
            distance = float(np.linalg.norm(center - crop_center))
            score = float(area) / (1.0 + distance / 100.0)
            if score > best_score:
                best_score = score
                best_box = (offset_x + x, offset_y + y, offset_x + x + width, offset_y + y + height)

        return best_box

    def _expand_box_from_mask(
        self,
        frame_shape: tuple[int, ...],
        mask: np.ndarray,
        seed_box: tuple[int, int, int, int],
        offset_x: int,
        offset_y: int,
    ) -> tuple[int, int, int, int]:
        frame_height, frame_width = frame_shape[:2]
        left, top, right, bottom = seed_box
        pad_x = max(16, int(frame_width * 0.04))
        pad_top = max(24, int(frame_height * 0.11))
        pad_bottom = max(16, int(frame_height * 0.05))

        search_left = max(offset_x, left - pad_x)
        search_right = min(offset_x + mask.shape[1], right + pad_x)
        search_top = max(offset_y, top - pad_top)
        search_bottom = min(offset_y + mask.shape[0], bottom + pad_bottom)

        local = mask[
            search_top - offset_y : search_bottom - offset_y,
            search_left - offset_x : search_right - offset_x,
        ]
        ys, xs = np.nonzero(local)
        if len(xs) == 0 or len(ys) == 0:
            return seed_box

        return (
            search_left + int(xs.min()),
            search_top + int(ys.min()),
            search_left + int(xs.max()) + 1,
            search_top + int(ys.max()) + 1,
        )

    @staticmethod
    def _region_to_pixels(frame_shape: tuple[int, ...], region: dict[str, Any]) -> tuple[int, int, int, int]:
        height, width = frame_shape[:2]
        left = int(round(width * float(region.get("left_ratio", 0.0))))
        right = int(round(width * float(region.get("right_ratio", 1.0))))
        top = int(round(height * float(region.get("top_ratio", 0.0))))
        bottom = int(round(height * float(region.get("bottom_ratio", 1.0))))
        left = max(0, min(width - 1, left))
        right = max(left + 1, min(width, right))
        top = max(0, min(height - 1, top))
        bottom = max(top + 1, min(height, bottom))
        return left, top, right, bottom
