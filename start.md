Windows 快速启动：

```powershell
.\.venv\Scripts\Activate.ps1
steam-rl-window-info --name "Hollow Knight Silksong"
```

把游戏窗口对应的 `game.window_id` 更新到 `configs/game.yaml`。
默认 `capture.mode: "window"` 会自动使用该 HWND 的游戏客户区截图。

截图测试
steam-rl-debug-capture --config configs/game.yaml --frames 5

测试动作：

```powershell
steam-rl-test-action --config configs/game.yaml --action jump --repeat 10 --resume
```

如果游戏处于暂停菜单，用 `--resume` 替代 `--focus`。
steam-rl-test-action --config configs/game.yaml --action noop --repeat 1 --resume

Measure-Command {
  steam-rl-test-action --config configs/game.yaml --action right_jump --repeat 50
}


steam-rl-train-ppo --config configs/game.yaml --timesteps 7000 --checkpoint-episodes 1 --checkpoint-dir runs/checkpoints_smoke --model-out runs/models/ppo_checkpoint_smoke --n-steps 64 --batch-size 64 --focus