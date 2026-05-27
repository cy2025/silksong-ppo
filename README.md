# Steam RL Windows 训练骨架

这个项目用于在 Windows 上训练 Steam 游戏的强化学习闭环：

1. 截取游戏窗口画面
2. 通过 Win32 `SendInput` 发送键盘动作
3. 每一步返回 reward
4. 一局结束后自动 reset
5. 使用 Stable-Baselines3 PPO 训练策略

当前骨架不绑定具体游戏。你需要在 `configs/game.yaml` 里配置窗口区域、动作按键、reset 按键序列和 reward 检测规则。

## 1. 环境准备

当前 Windows 虚拟环境目录为 `.venv`。

```powershell
cd "H:\game rl project"
.\.venv\Scripts\Activate.ps1
```

如果需要重新创建环境：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
```

如果 PowerShell 禁止激活虚拟环境，先执行：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

如果游戏以管理员权限运行，PowerShell/训练脚本也需要用管理员权限启动，否则 Windows 可能拦截聚焦或输入。

## 2. 基础检查

确认命令入口可用：

```powershell
steam-rl-window-info --help
```

查看可见窗口列表：

```powershell
steam-rl-window-info --list
```

在 VSCode 集成终端里运行命令时，前台窗口通常会变成 VSCode，所以推荐按窗口标题读取游戏窗口：

```powershell
steam-rl-window-info --name "Hollow Knight Silksong"
```

`--focused` 只适合在独立 PowerShell 里使用，并且需要先手动切到游戏窗口再执行命令：

```powershell
steam-rl-window-info --focused
```

把输出里的 `game.window_id` 写进 `configs/game.yaml`。默认 `capture.mode: "window"` 会在每次截图时自动读取这个 HWND 的游戏客户区，不需要再手动维护 `capture.region`。

如果窗口标题匹配到多个窗口，把游戏本体窗口的 `window_id` 写进 `game.window_id`。游戏重启后 HWND 通常会变化，需要重新确认；如果标题唯一，可以保持 `window_id: null`，脚本会按 `game.window_title` 自动查找窗口。

## 3. 截图测试

先打开游戏并进入可操作画面，然后运行：

```powershell
steam-rl-debug-capture --config configs/game.yaml --frames 5
```

输出会写到：

```text
runs/debug/
```

确认保存出来的图片正好是游戏区域。如果不对，优先检查 `game.window_id` 是否仍然是当前游戏窗口；只有在你把 `capture.mode` 改成 `"region"` 时，才需要手动调整 `capture.region`。

## 4. 输入测试

单独测试一个动作：

```powershell
steam-rl-test-action --config configs/game.yaml --action right --repeat 10 --focus
```

如果游戏当前处于暂停菜单，用 `--resume`：

```powershell
steam-rl-test-action --config configs/game.yaml --action right --repeat 10 --resume
```

如果角色没有移动，先确认游戏窗口被聚焦，再检查 `control.key_map` 和 `actions` 里的按键名。默认支持 `Left`、`Right`、`Up`、`Down`、`space`、`Return`、`Escape`、`F1` 到 `F24` 和普通字母数字。

动作支持两种写法：

```yaml
- name: "jump_right"
  hold_keys: ["jump", "right"]

- name: "right_attack"
  hold_keys: ["right"]
  tap_keys: ["attack"]
```

`hold_keys` 表示这一帧持续按住的键。下一帧选择新的动作时，程序会自动松开不再需要的键、按下新增的键。比如 agent 连续选择 `jump_right`、`jump_left`、`jump`，C 会一直保持按下，同时方向会从右切到左再切回无方向；当下一步选择 `noop`、`left` 或 `right` 时，C 会被松开。

`tap_keys` 表示短按一次的键，适合攻击、冲刺、工具等瞬发动作。测试高跳可以重复同一个持续动作：

```powershell
steam-rl-test-action --config configs/game.yaml --action jump --repeat 12 --focus
steam-rl-test-action --config configs/game.yaml --action jump_right --repeat 12 --focus
```

## 5. Episode Flow 脚本闭环

复杂 boss 战建议先把进场/退场脚本调通，再接 PPO。配置在 `configs/game.yaml` 的 `episode_flow` 段：

```yaml
episode_flow:
  enabled: false
  episode_reset:
    enabled: false
  episode_start:
    enabled: false
```

`episode_reset` 负责从游戏内/暂停/战斗结束状态回到主菜单。`episode_start` 负责从主菜单开始游戏、选择存档4、移动到 CG 入口、进入 CG、等待 boss 战开始。

单独测试 reset 状态机：

```powershell
steam-rl-flow reset --config configs/game.yaml --focus
```

单独测试 start 状态机：

```powershell
steam-rl-flow start --config configs/game.yaml --focus
```

连续测试 reset + start：

```powershell
steam-rl-flow full --config configs/game.yaml --focus
```

这些流程需要你先准备模板图片，例如：

```text
templates/main_menu_start.png
templates/entry_prompt.png
templates/fight_started.png
```

每个 `wait_until` / `hold_until` 都有 `max_seconds`，超时会保存截图到 `runs/flow_debug/`，方便定位卡在哪个界面。

等 `steam-rl-flow full` 能连续稳定跑通后，再把：

```yaml
episode_flow:
  enabled: true
  episode_reset:
    enabled: true
  episode_start:
    enabled: true
```

此时 `env.reset()` 会自动运行 `episode_reset -> episode_start`，PPO 只负责 boss 战阶段。

## 6. 随机闭环测试

确认截图和动作输入都正常后，运行随机 agent：

```powershell
steam-rl-random --config configs/game.yaml --episodes 3 --focus
```

如果启动前游戏处于暂停菜单：

```powershell
steam-rl-random --config configs/game.yaml --episodes 3 --resume
```

这一步的目标是确认游戏能动、reward 有值、死亡或超时后能 reset，且连续多局不会卡死。

## 7. PPO 训练

随机闭环稳定后再开始训练：

```powershell
steam-rl-train-ppo --config configs/game.yaml --timesteps 100000 --focus
```

默认每 10 局会在 `runs/checkpoints/` 保存一次 checkpoint，并同步更新一个 `ppo_first_loop_latest.zip`：

```text
runs/checkpoints/ppo_first_loop_episode_000010_steps_60000.zip
runs/checkpoints/ppo_first_loop_latest.zip
```

从最近的 checkpoint 继续训练：

```powershell
steam-rl-train-ppo --config configs/game.yaml --timesteps 100000 --load-model runs/checkpoints/ppo_first_loop_latest.zip --resume
```

如果要从 checkpoint 继续训练并调整 PPO 超参，加上 `--override-hparams`，再传新的 `--learning-rate` / `--n-steps` / `--batch-size`。

TensorBoard：

```powershell
tensorboard --logdir runs/logs
```

## 8. 主要定制点

- `configs/game.yaml`: 填真实游戏窗口区域、动作、reset 流程
- `src/steam_rl/reward.py`: 把默认 reward 换成更贴近游戏的检测方式
- `src/steam_rl/reset.py`: 如果游戏重开流程复杂，在这里写状态机
单步时长 ≈ hold_seconds + post_action_sleep_seconds
通过单步时长控制输入频率

推荐先让 `steam-rl-random` 连续跑 10 局，再开始 PPO。PPO 对环境问题很敏感，环境不稳时训练曲线会很难判断。
