from __future__ import annotations

import argparse

import numpy as np

from steam_rl.env import SteamGameEnv
from steam_rl.config import load_config
from steam_rl.focus import focus_game_window, resume_game_window


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a random policy against the configured game env.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before starting.")
    parser.add_argument("--resume", action="store_true", help="Focus the game window and press game.resume_key before starting.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.resume:
        resume_game_window(config)
    elif args.focus:
        focus_game_window(config)

    env = SteamGameEnv(args.config)
    try:
        for episode in range(args.episodes):
            _, _ = env.reset()
            total_reward = 0.0
            terminated = False
            truncated = False

            while not terminated and not truncated:
                mask = env.action_masks()
                valid_actions = np.flatnonzero(mask)
                action = int(env.np_random.choice(valid_actions))
                _, reward, terminated, truncated, info = env.step(action)
                total_reward += reward

            print(
                f"episode={episode + 1} total_reward={total_reward:.3f} "
                f"steps={info['step_count']} terminated={terminated} truncated={truncated} "
                f"outcome={info.get('reward', {}).get('outcome')} "
                f"terms={info.get('reward', {}).get('reward_terms')}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
