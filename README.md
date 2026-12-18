# Shoumen · T1 Keeper 50 Hz 恢复与部署验证

本分支用 500 Hz Newton 物理和 50 Hz 策略，从随机初始化直接训练侧移、侧扑和跳跃。三个独立的 PPO Actor 在同一批仿真环境中采样。从第一个 rollout 起，三个技能都使用新生成的 Keeper 参考，训练不依赖旧权重或父模型。

`50-recovery` 从 `50` 的 `c587228` 分出。可以继续使用已有的 50 Hz `incoming/keeper_v1.npz`。新控制器提前 200 ms 读取已提交的曲线，落地后逐渐减小相对站姿的关节目标偏移。训练增加持续回正奖励和镜像损失，侧扑曲线按 Keeper 关键帧重新标定。具体参数见 [Keeper 训练与验证](docs/KEEPER.md)。

本次更新直接保留在 `50-recovery`。低层使用带噪声和延迟的编码器计算足距，以复位时 IMU 航向为零，曲线只输入相对起点的偏移。训练时每个控制周期统计 10 次物理步的关节力矩、速度达限和四足支撑。新低层训练默认使用 `deploy-wide`，重点覆盖低摩擦、滚动摩擦、质量与质心误差、电机偏差和 2 ms 粒度的指令延迟。保留 `deploy` 和 `baseline` 供对照。建议同时查看六组方向的动作、恢复和驱动数据。

## 从零训练

使用已装好 Isaac Lab 的 Python 3.12 环境并准备好 T1-V2 模型。首次运行请先看[服务器安装](SERVER_REPRODUCTION.md)和[动作先验导入](docs/KEEPER.md)。原始动作、关节参考表、机器人资产和模型均由运行机器单独提供。

```bash
bash scripts/train_50hz.sh --check
bash scripts/train_50hz.sh --from-scratch --skill-seeds 41 42 43 --dr-preset deploy-wide \
  --num-envs 4096 --horizon 40 --total-updates 20000 --output runs/50-recovery-wide
```

训练从第 0 轮的随机策略开始，每 250 轮保存一次。上面的 20,000 轮是一个示例预算。续训时使用同一目录与参数，去掉 `--from-scratch`，把 `--total-updates` 设为新的累计目标。训练与评估都会校验参考、控制、奖励和时钟指纹。原 `50` 的权重仍需在 `c587228` 上评估，更早的恢复策略使用 `ce65e0a`。

## 从已有 deploy 快照扩大随机域

可从 `50-recovery` 的 `f7ab86c` 原生三技能快照继续训练。以下命令假设旧快照在第 12,750 轮，包含 `manifest.json` 和三份完整 PPO 权重，且新目录尚未使用。先用旧权重在两个预设上跑下方的独立评估，记录未微调时的差距。

```bash
CKPT=runs/50-recovery-dr/milestones/update_0012750
bash scripts/train_50hz.sh --resume-from "$CKPT" --dr-preset deploy-wide \
  --output runs/50-recovery-wide --num-envs 4096 --horizon 40 --total-updates 20000
```

上限是累计 20,000 轮。导入时保留 PPO 优化器和更新计数，按新随机域重置环境，旧域的最后一条训练指标不会算到新域。原目录续训按 `run.json` 使用原预设。在新目录仅给 `--resume-from` 也会继承原预设，切换时请明确给出 `--dr-preset deploy-wide`。通过 `dr_resolved.yaml` 核对实际抽样范围与首次复位读数。

## 时序和输入

| 模块 | 频率 | 每次更新 |
| --- | ---: | --- |
| Newton 物理与显式腿部 PD | 500 Hz | 2 ms，按最新关节状态重新计算力矩 |
| 低层策略 | 50 Hz | 每 20 ms 发出一次滤波目标，PD 按模拟传输延迟接收 |
| Planner 和 ToF 接口 | 10 Hz | 每 5 次低层动作决策一次 |

低层观测为 438 维，含 5 个曲线控制点、相位、16 帧关节与姿态历史、15 帧动作目标历史以及指令足距和编码器正解足距。每个 Actor 输出 12 个归一化腿关节目标。后轮仅施加被动阻尼。动作参考用于训练打分，策略输入不含动作表和球的真值。上层传感器接入见 [ONBOARD.md](docs/ONBOARD.md)。

## 独立评估

在同一 Python 环境中指定完整的三技能快照。以下以旧版第 12,750 轮为例。微调后将 `CKPT` 切到新的冻结快照，保持评估参数不变。每个技能左右各 64 次，共 384 个首回合。

```bash
CKPT=runs/50-recovery-dr/milestones/update_0012750
for dr in deploy deploy-wide deploy-wide-slick deploy-wide-grip; do
  python scripts/eval.py --checkpoint-dir "$CKPT" --num-envs 96 --trials-per-side 64 \
    --seed 482901 --dr-preset "$dr" --save-traces || break
done

# 同一套新权重，改用旧分支的目标曲线，其他参数不动
python scripts/eval.py --checkpoint-dir "$CKPT" --num-envs 96 --trials-per-side 64 \
  --seed 482901 --dr-preset baseline --save-traces --baseline-curves
```

`--dr-preset baseline` 选择随机化范围，`--baseline-curves` 单独切换目标几何。比较新旧分支时，应在新分支使用旧目标曲线，固定训练预算、评估种子、环境数和资产，并核对输入。新曲线上的分数单独报告。每次的 `summary.md` 都会标注所用曲线。

`report.json` 的 `overall.deployment.ready_pass` 统计动作、拦截、朝向及末秒支撑、机身速度与驱动约束同时满足的回合。`ready_without_limits` 进一步要求全回合未触及模型力矩或转速上限。查看 `table` 分方向结果和 `dr_bins` 分延迟、摩擦统计，避免平均值掩盖某一技能的失败。旧版没有的指标不能当作零分。导出与回放见 [低层接口](docs/ONBOARD.md)。

无球评估只能验收低层动作，真实拦截率需有球闭环验证。工程与验证细节见 [KEEPER.md](docs/KEEPER.md)。第三方资产见 [THIRD_PARTY.md](THIRD_PARTY.md)。
