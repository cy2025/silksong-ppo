from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3.common.monitor import Monitor

from steam_rl.config import load_config
from steam_rl.env import SteamGameEnv
from steam_rl.focus import focus_game_window, resume_game_window


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on the configured Steam game env.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--log-dir", default="runs/logs")
    parser.add_argument("--model-out", default="runs/models/ppo_first_loop")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before starting.")
    parser.add_argument("--resume", action="store_true", help="Focus the game window and press game.resume_key before starting.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.resume:
        resume_game_window(config)
    elif args.focus:
        focus_game_window(config)

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)

    base_env = SteamGameEnv(args.config)
    env = Monitor(base_env, filename=str(Path(args.log_dir) / "monitor.csv"))
    model_class: type
    if config.get("action_mask", {}).get("enabled", False):
        try:
            from sb3_contrib import MaskablePPO
            from sb3_contrib.common.wrappers import ActionMasker
        except ImportError as exc:
            raise RuntimeError(
                "action_mask.enabled is true, so training requires sb3-contrib. "
                "Install project dependencies again or run: pip install sb3-contrib"
            ) from exc

        env = ActionMasker(env, lambda wrapped_env: wrapped_env.unwrapped.action_masks())
        model_class = MaskablePPO
    else:
        from stable_baselines3 import PPO

        model_class = PPO

    try:
        model = model_class(
            "CnnPolicy",
            env,
            verbose=1,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            tensorboard_log=args.log_dir,
        )
        model.learn(total_timesteps=args.timesteps)
        model.save(args.model_out)
        print(f"saved model to {args.model_out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
