from __future__ import annotations

import argparse
import time

from steam_rl.capture import ScreenCapture
from steam_rl.config import load_config
from steam_rl.focus import focus_game_window
from steam_rl.focus import resume_game_window
from steam_rl.reward import Rewarder


def main() -> None:
    parser = argparse.ArgumentParser(description="Print reward detector signals from captured frames.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before capturing.")
    parser.add_argument("--resume", action="store_true", help="Focus the game window and press game.resume_key first.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.resume:
        resume_game_window(config)
    elif args.focus:
        focus_game_window(config)

    capture = ScreenCapture(config)
    rewarder = Rewarder(config)
    try:
        first_frame = capture.grab_rgb()
        rewarder.reset(first_frame)
        print(f"training_started={rewarder.is_training_started(first_frame)}")
        for index in range(args.frames):
            frame = first_frame if index == 0 else capture.grab_rgb()
            result = rewarder.evaluate(frame, {"name": "noop"}, truncated=False)
            print(
                f"frame={index} reward={result.reward:.4f} terminated={result.terminated} "
                f"outcome={result.outcome} info={result.info}"
            )
            time.sleep(args.delay)
    finally:
        capture.close()


if __name__ == "__main__":
    main()
