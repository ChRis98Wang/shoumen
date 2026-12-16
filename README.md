# Shoumen · T1 Keeper 50 Hz

本分支用 500 Hz Newton 物理和 50 Hz 策略，从随机初始化直接训练侧移、侧扑和跳跃。三个独立的 PPO Actor 在同一批仿真环境中采样。从第一个 rollout 起，三个技能都使用新生成的 Keeper 参考，训练不依赖旧权重或父模型。

## 从零训练

使用已装好 Isaac Lab 的 Python 3.12 环境并准备好 T1-V2 模型。首次运行请先看[服务器安装](SERVER_REPRODUCTION.md)和[动作先验导入](docs/KEEPER.md)。原始动作、关节参考表、机器人资产和模型均由运行机器单独提供。

```bash
bash scripts/train_50hz.sh --check
bash scripts/train_50hz.sh --from-scratch --skill-seeds 41 42 43 \
  --num-envs 4096 --horizon 40 --total-updates 20000 --output runs/50hz
```

训练从第 0 轮的随机策略开始，每 250 轮保存一次。上面的 20,000 轮是一个示例预算。续训时使用同一目录与参数，去掉 `--from-scratch`，把 `--total-updates` 设为新的累计目标。训练与评估都会校验参考、控制、奖励和时钟指纹。原 30 Hz 权重不能直接使用。

## 时序和输入

| 模块 | 频率 | 每次更新 |
| --- | ---: | --- |
| Newton 物理与显式腿部 PD | 500 Hz | 2 ms，按最新关节状态重新计算力矩 |
| 低层策略 | 50 Hz | 20 ms，连续 10 个物理步使用同一滤波目标 |
| Planner 和 ToF 接口 | 10 Hz | 每 5 次低层动作决策一次 |

低层观测为 438 维，含 5 个曲线控制点、相位、16 帧关节与姿态历史、15 帧动作目标历史以及指令和实际双前足间距。每个 Actor 输出 12 个归一化腿关节目标。后轮仅施加被动阻尼。动作参考用于训练打分，策略输入不含动作表和球的真值。上层传感器接入见 [ONBOARD.md](docs/ONBOARD.md)。

## 独立评估

在同一 Python 环境中指定完整的三技能快照。每个技能左右各 64 次，共 384 个首回合。

```bash
python scripts/eval.py --checkpoint-dir runs/50hz/milestones/update_0020000 \
  --num-envs 96 --trials-per-side 64 --seed 482901 --dr-preset baseline --save-traces
```

先看动作幅度、关键步中点与双足同时命中率，再看末秒站稳、朝向和每组提前失败。无球评估只能验收低层动作，真实拦截率需有球闭环验证。工程与验证细节见 [KEEPER.md](docs/KEEPER.md)。第三方资产见 [THIRD_PARTY.md](THIRD_PARTY.md)。
