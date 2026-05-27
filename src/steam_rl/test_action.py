from __future__ import annotations

import argparse
import time
from typing import Any

from steam_rl.config import load_config
from steam_rl.controller import build_controller
from steam_rl.focus import focus_game_window, resume_game_window


def _find_action(actions: list[dict[str, Any]], action: str) -> dict[str, Any]:
    if action.isdigit():
        index = int(action)
        if index < 0 or index >= len(actions):
            raise SystemExit(f"Action index out of range: {index}")
        return actions[index]

    for item in actions:
        if item.get("name") == action:
            return item

    names = ", ".join(str(item.get("name", index)) for index, item in enumerate(actions))
    raise SystemExit(f"Unknown action: {action}. Available actions: {names}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one configured action to the game window.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--action", default="right", help="Action name or index from configs/game.yaml.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before sending input.")
    parser.add_argument("--resume", action="store_true", help="Focus the game window and press game.resume_key before sending input.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.resume:
        resume_game_window(config)
    elif args.focus:
        focus_game_window(config)

    action = _find_action(config.get("actions", []), args.action)
    controller = build_controller(config)
    control_config = config.get("control", {})
    default_hold_seconds = float(control_config.get("default_hold_seconds", 0.08))
    post_action_sleep_seconds = float(control_config.get("post_action_sleep_seconds", 0.02))
    target_step_seconds = float(control_config.get("target_step_seconds", 0.0))
    step_seconds = float(action.get("step_seconds", action.get("hold_seconds", default_hold_seconds)))
    tap_hold_seconds = float(action.get("tap_hold_seconds", default_hold_seconds))

    try:
        for _ in range(args.repeat):
            step_started = time.monotonic()
            hold_keys = action.get("hold_keys")
            if hold_keys is None:
                controller.perform(list(action.get("keys", [])), step_seconds)
            else:
                target_hold_keys = list(hold_keys)
                controller.set_held(target_hold_keys)
                tap_keys = [key for key in list(action.get("tap_keys", [])) if key not in set(target_hold_keys)]
                if tap_keys:
                    controller.perform(tap_keys, tap_hold_seconds)
                time.sleep(step_seconds)
            if post_action_sleep_seconds > 0:
                time.sleep(post_action_sleep_seconds)
            if target_step_seconds > 0:
                elapsed = time.monotonic() - step_started
                remaining = target_step_seconds - elapsed
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        controller.release_all()

    print(
        f"sent action={action.get('name', args.action)} "
        f"keys={action.get('keys', [])} hold_keys={action.get('hold_keys', [])} "
        f"tap_keys={action.get('tap_keys', [])}"
    )


if __name__ == "__main__":
    main()
