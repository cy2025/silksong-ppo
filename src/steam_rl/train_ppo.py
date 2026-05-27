from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from steam_rl.config import load_config
from steam_rl.env import SteamGameEnv
from steam_rl.focus import focus_game_window, resume_game_window


class EpisodeCheckpointCallback(BaseCallback):
    def __init__(
        self,
        checkpoint_dir: str | Path,
        save_freq_episodes: int,
        name_prefix: str,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_freq_episodes = save_freq_episodes
        self.name_prefix = name_prefix
        self.episode_count = 0

    def _init_callback(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        if dones is None:
            return True

        for done in np.asarray(dones).ravel():
            if not bool(done):
                continue
            self.episode_count += 1
            if self.episode_count % self.save_freq_episodes == 0:
                self.save_checkpoint()
        return True

    def save_checkpoint(self) -> Path:
        checkpoint_path = self.checkpoint_dir / (
            f"{self.name_prefix}_episode_{self.episode_count:06d}_steps_{self.num_timesteps}.zip"
        )
        self.model.save(checkpoint_path)
        latest_path = self.checkpoint_dir / f"{self.name_prefix}_latest.zip"
        self.model.save(latest_path)
        if self.verbose > 0:
            print(f"saved checkpoint to {checkpoint_path}")
            print(f"updated latest checkpoint at {latest_path}")
        return checkpoint_path


def _checkpoint_prefix(model_out: str) -> str:
    return Path(model_out).stem or "ppo"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on the configured Steam game env.")
    parser.add_argument("--config", default="configs/game.yaml")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--log-dir", default="runs/logs")
    parser.add_argument("--model-out", default="runs/models/ppo_first_loop")
    parser.add_argument("--load-model", help="Resume training from a saved PPO checkpoint/model zip.")
    parser.add_argument("--checkpoint-dir", default="runs/checkpoints")
    parser.add_argument(
        "--checkpoint-episodes",
        type=int,
        default=10,
        help="Save a checkpoint after this many completed episodes. Use 0 to disable.",
    )
    parser.add_argument(
        "--override-hparams",
        action="store_true",
        help="When loading a checkpoint, apply the current CLI PPO hyperparameters instead of the saved ones.",
    )
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--focus", action="store_true", help="Focus the configured game window before starting.")
    parser.add_argument("--resume", action="store_true", help="Focus the game window and press game.resume_key before starting.")
    args = parser.parse_args()
    if args.checkpoint_episodes < 0:
        raise ValueError("--checkpoint-episodes must be >= 0")

    config = load_config(args.config)
    if args.resume:
        resume_game_window(config)
    elif args.focus:
        focus_game_window(config)

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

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
        if args.load_model:
            load_kwargs = {"tensorboard_log": args.log_dir, "verbose": 1}
            if args.override_hparams:
                load_kwargs.update(
                    {
                        "n_steps": args.n_steps,
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                    }
                )
            model = model_class.load(args.load_model, env=env, **load_kwargs)
            print(f"loaded model from {args.load_model}")
        else:
            model = model_class(
                "CnnPolicy",
                env,
                verbose=1,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                tensorboard_log=args.log_dir,
            )

        checkpoint_callback = None
        if args.checkpoint_episodes > 0:
            checkpoint_callback = EpisodeCheckpointCallback(
                checkpoint_dir=args.checkpoint_dir,
                save_freq_episodes=args.checkpoint_episodes,
                name_prefix=_checkpoint_prefix(args.model_out),
            )

        try:
            model.learn(
                total_timesteps=args.timesteps,
                callback=checkpoint_callback,
                reset_num_timesteps=not bool(args.load_model),
            )
        except KeyboardInterrupt:
            interrupt_path = Path(args.checkpoint_dir) / (
                f"{_checkpoint_prefix(args.model_out)}_interrupted_steps_{model.num_timesteps}.zip"
            )
            model.save(interrupt_path)
            print(f"training interrupted; saved model to {interrupt_path}")
            return
        except Exception:
            error_path = Path(args.checkpoint_dir) / (
                f"{_checkpoint_prefix(args.model_out)}_error_steps_{model.num_timesteps}.zip"
            )
            model.save(error_path)
            print(f"training failed; saved model to {error_path}")
            raise
        else:
            model.save(args.model_out)
            print(f"saved model to {args.model_out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
