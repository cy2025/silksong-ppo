from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from steam_rl.capture import ScreenCapture
from steam_rl.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture frames from the configured game region.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--out", default="runs/debug")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = ScreenCapture(config)
    try:
        for index in range(args.frames):
            frame_rgb = capture.grab_rgb()
            out_path = out_dir / f"frame_{index:04d}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            print(f"saved {out_path}")
    finally:
        capture.close()


if __name__ == "__main__":
    main()
