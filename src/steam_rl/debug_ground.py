from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from steam_rl.capture import ScreenCapture
from steam_rl.config import load_config
from steam_rl.focus import focus_game_window
from steam_rl.focus import resume_game_window
from steam_rl.ground_detection import GroundLineDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture frames and draw grounded detection overlays.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--out", default="runs/ground_debug")
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before capturing.")
    parser.add_argument("--resume", action="store_true", help="Focus the game window and press game.resume_key first.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.resume:
        resume_game_window(config)
    elif args.focus:
        focus_game_window(config)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = ScreenCapture(config)
    detector = GroundLineDetector(config)
    try:
        for index in range(args.frames):
            frame_rgb = capture.grab_rgb()
            detection = detector.update(frame_rgb)
            overlay_rgb = detector.draw_debug(frame_rgb, detection)
            out_path = out_dir / f"ground_{index:03d}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
            print(f"{out_path} {detection.as_info()}")
            time.sleep(args.delay)
    finally:
        capture.close()


if __name__ == "__main__":
    main()
