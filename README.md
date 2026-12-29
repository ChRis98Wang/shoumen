# Shoumen · T1 Keeper 50 Hz 恢复与部署验证

## 1.80 × 1.20 m 实机球门与贝塞尔曲线

场景、发球、空门对照和判分统一按门柱内侧净宽 1.80 m、横梁下沿净高 1.20 m。3 号球半径约 9.71 cm，整球通过时门线球心横向极限约 ±0.803 m，高度约 0.097–1.103 m。旧门评估留作历史记录，同种子也需重新跑空门和有人、无人配对。

### 已有大球门底层，增加 0–3 kg 机身负载

在原训练机的底层 Kit 环境中，将 `EVAL` 设为已完成的 **goal180 三技能评估目录**。脚本从 `report.json` 找到固定快照，逐一核对清单和三份权重，自动设置大球门曲线、URDF 和 `deploy-wide-3kg`。沿用原 PPO 模型、优化器、种子、轻落地配置和轮数。默认在独立目录多训两轮，打印 `dr_resolved.yaml` 里的实际负载样本。用同一评估目录再次调用会接着该新目录训练，保留原始快照。

```bash
python3 scripts/goal180_payload.py "${EVAL:?请先指定已完成的评估目录}"
```

确认三技能轮数、负载和训练日志正常后，可继续到指定的累计轮数。例如从第 40,000 轮先到第 40,002 轮，再到第 50,000 轮。

```bash
python3 scripts/goal180_payload.py "$EVAL" --total-updates 50000
```

加 `--dry-run` 只校验文件并打印命令。直接使用 `train_50hz.sh --resume-from` 时，需显式传 `--dr-preset deploy-wide-3kg` 并指定新 `--output`，省略预设会继承父权重。原来的 `deploy-wide` 保留 −0.5 至 +1 kg。对比新旧底层时，要用同一预设重新评估两组权重。

### 从旧门三技能迁移至大球门

在原训练机上，把下方参数换成旧配对评估中对应种子的启动记录。脚本自动启用新曲线，校验第 20,000 轮 Planner 和原第 35,000 轮轻落地三技能快照。它会检查几何覆盖和环境，用 768 个独立技能回合评估旧底层，再在新目录中迁移三技能到 35,002 轮。需原底层的 Kit 环境、URDF、Keeper 先验和完整 PPO 状态。

```bash
bash scripts/goal180_probe.sh "runs/people-ab-${TAG}/${SEED}/baseline_launch.json"
```

查看新目录的 `eval/summary.md`，分开检查两侧、顶部、两个上角的样本数、关键帧误差和末秒站稳率。独立技能评估使用 200 ms 准备时间。决定是否长训时还要结合新底层在实际 Planner 时序下的配对回放。

底层验收后，使用 [大球门 Planner 入口](docs/EGO_PLANNER.md#实机门框与旧权重迁移) 的 `bash scripts/ego_fast.sh goal180`。它自动选择新曲线、10 Hz ToF、50 Hz 决策、走动行人和组合奖励。感知需用实机门框重新采集。原先的三技能短训脚本不会启动 Planner。参见[高球起跳和地滚球回放](docs/EGO_PLANNER.md#高球出手实际离地与地滚球抖动)，含 100 与 200 ms 准备时间对照。

绕过该入口手动运行新曲线的训练、评估、回放和导出时，在同一终端执行 `export SHOUMEN_KEEPER_CURVE=goal180`。未设置时沿用旧权重的 `legacy` 动作解释，门框仍为新尺寸。新曲线用相对初始双前足中点的横移和抬升指定关键帧，反解四次贝塞尔的第二控制点，保留落地约束。跳跃能同时指定侧向 0–0.90 m 和抬升 0.32–1.20 m。`scripts/check_goal_coverage.py` 在标称站姿检查门线球心平面的指令覆盖。运动中的前足可达性、提前拦截面上的高球和扑救率需要动力学验证。

本分支用 500 Hz Newton 物理和 50 Hz 策略，从随机初始化直接训练侧移、侧扑和跳跃。三个独立的 PPO Actor 在同一批仿真环境中采样。从第一个 rollout 起，三个技能都使用新生成的 Keeper 参考，训练不依赖旧权重或父模型。

`50-recovery` 从 `50` 的 `c587228` 分出。可以继续使用已有的 50 Hz `incoming/keeper_v1.npz`。新控制器提前 200 ms 读取已提交的曲线，落地后逐渐减小相对站姿的关节目标偏移。训练增加持续回正奖励和镜像损失，侧扑曲线按 Keeper 关键帧重新标定。具体参数见 [Keeper 训练与验证](docs/KEEPER.md)。

本次更新直接保留在 `50-recovery`。低层使用带噪声和延迟的编码器计算足距，以复位时 IMU 航向为零，曲线只输入相对起点的偏移。训练时每个控制周期统计 10 次物理步的关节力矩、速度达限和四足支撑。新低层训练按曲线选用 `deploy-wide-3kg`（大球门）或 `deploy-wide`（旧曲线），重点覆盖低摩擦、滚动摩擦、质量与质心误差、电机偏差和 2 ms 粒度的指令延迟。保留 `deploy` 和 `baseline` 供对照。建议同时查看六组方向的动作、恢复和驱动数据。

## 已有 50 Hz 三技能，训练 Dot 高层

**Isaac Lab 3.1** 请按 [Dot 自视角 Planner 训练与评估](docs/EGO_PLANNER.md) 使用 `bash scripts/ego_lab31.sh`。在独立环境里依次执行 `smoke`、`probe` 和 `train`，可复用旧训练的冻结资产，从零重训高层。

Isaac Lab 3.0 入口 `bash scripts/train_ego_50hz.sh` 默认读取本机第 30,000 轮三技能归档，缺少预测器时先构建 50 Hz 配套的 CNN 和 GRU。进入 PPO 后只训练 10 Hz 高层，保留 50 Hz Keeper 和 500 Hz 物理设置。

[Lab 3.1 桌面回放](docs/EGO_PLANNER.md#isaac-lab-31-桌面回放)默认开启 **Auto next**，连续循环当前种子的 256 条球路。关闭勾选后单球循环。

## 用第 30,000 轮快照试训轻落地

在原底层 Isaac Lab 3.0 环境里运行。先设好 `SHOUMEN_ISAACSIM_PYTHON`、URDF 和 Keeper 先验。以下示例用完整的三技能 PPO 快照，在新目录中先跑两轮检查导入、物理采样和训练日志。确认正常后沿用该目录续到第 30,250 轮。轮数均为累计值。

```bash
bash scripts/train_50hz.sh --check
LOW=runs/50-recovery-realign/milestones/update_0030000
OUT=runs/50-recovery-soft
args=(--resume-from "$LOW" --output "$OUT" --dr-preset deploy-wide --soft-landing \
      --num-envs 4096 --horizon 40)
bash scripts/train_50hz.sh "${args[@]}" --total-updates 30002
# 检查首两轮后继续
bash scripts/train_50hz.sh "${args[@]}" --total-updates 30250
```

- `--soft-landing` 对侧扑第 16 步至第 50 步、跳跃第 13 步至第 50 步生效，覆盖动作结束后 0.5 秒。保留原拦截、双足、恢复和失败项。侧移沿用原奖励，默认训练命令仍更新三份策略。未开启时新训练沿用旧目标，已有轻落地目录会继承配置。训练参数和源码指纹写入 `soft_landing`，切换目标需要另选输出目录。
- 每 2 ms 计算机身基座质心向下速率的减小量，包括腾空阶段。只惩罚本回合窗口内新出现的最大急刹，超过 0.03 m/s 开始计，累计最多 0.85。每个 20 ms 窗另对下落峰速超过 0.45 m/s、单足法向力超过整机重力的部分施加有上限的惩罚。力按同一只脚的所有地面接触点求和，再取四脚和十个物理步中的最大值。XPBD 的力峰值可能低估急停，需结合速度变化看。这些尺度用于训练，不能作为硬件限值。
- 500 Hz 物理、50 Hz 控制、动作先验和观测保持原样。新增信号仅供训练打分和评估。原 Planner 检查底层权重哈希，回放旧 Planner 继续用原来的三份权重。验证新底层后，使用新三技能目录重新配套训练高层。

用相同的随机域和种子比较新旧快照，每份快照测 384 个无球首回合。

```bash
for ckpt in "$LOW" "$OUT/milestones/update_0030250"; do
  "$SHOUMEN_ISAACSIM_PYTHON" scripts/eval.py --checkpoint-dir "$ckpt" \
    --num-envs 48 --trials-per-side 64 --seed 482901 --dr-preset deploy-wide --landing-report || break
done
```

查看各自评估目录的 `landing.json`。分技能、左右方向比较 `landing_peak_braking_dv_mps`、`landing_peak_down_speed_mps` 和 `landing_peak_force_n` 的 P50 与 P95。分位数只用完整窗口，另列不完整和完全未承重的数量。结合原报告确认拦截点、双足姿态、末秒站稳、偏航、滑移与失败数没有退步。需要逐步诊断时另加 `--diagnostic-trials-per-side 64`。

## 从 22,750 轮继续训练

这次调整了拦截后的回正、前足接触点滑移、连续触限和关键步足距奖励。恢复第 50 步可用调节幅度从 55% 提到 68.32%，末尾仍为 10%。新代码默认写入 `runs/50-recovery-realign`。原始权重和训练记录保留在原目录。

使用已装好 Isaac Lab 的 Python 3.12 环境和原训练的 T1-V2、Keeper 参考。以下以 `79c64fa` 的归档快照为例。若训练目录名不同，只调整 CKPT。快照应包含 `manifest.json`、`sidestep.pt`、`dive.pt` 和 `jump.pt`，三份均须带原生 PPO 状态。

```bash
bash scripts/train_50hz.sh --check
CKPT=runs/50-recovery-wide/milestones/update_0022750
bash scripts/train_50hz.sh --resume-from "$CKPT" --dr-preset deploy-wide \
  --output runs/50-recovery-realign --num-envs 4096 --horizon 40 --total-updates 30000
```

目标为累计 30,000 轮，即再训 7,250 轮。中断后在同一新目录用相同命令续训即可。建议从第 23,000 轮起每 250 轮留出评估一次。只看奖励曲线不能验证落地、朝向或拦截是否改善。

- 仅在新目录显式导入 `79c64fa` 或 `f7ab86c` 的同代三技能快照。保留 Actor、Critic、优化器、策略随机状态与训练计数，重置环境和奖励的历史状态。旧指标不写入新训练日志。`run.json` 中的 `keeper_transfer` 记录父代来源和指纹，`dr_resolved.yaml` 记录实际随机域与首次复位读数。
- 旧权重的原始表现用其对应提交评估。新目录中刚导入的同轮权重使用新版动作缩放，可作为微调前对照。不得将旧代码导出的 Actor 包与新版回放混用。
- 训练侧姿态、接触及电机信号只用于打分和统计，Actor 仍使用同一 438 维观测，不读世界坐标或球真值。

## 从零训练

首次运行请先看[服务器安装](SERVER_REPRODUCTION.md)和[动作先验导入](docs/KEEPER.md)。原始动作、关节参考表、机器人资产和模型均由运行机器单独提供。

```bash
bash scripts/train_50hz.sh --check
bash scripts/train_50hz.sh --from-scratch --skill-seeds 41 42 43 --dr-preset deploy-wide \
  --num-envs 4096 --horizon 40 --total-updates 20000 --output runs/50-recovery-scratch
```

## 时序和输入

| 模块 | 频率 | 每次更新 |
| --- | ---: | --- |
| Newton 物理与显式腿部 PD | 500 Hz | 2 ms，按最新关节状态重新计算力矩 |
| 低层策略 | 50 Hz | 每 20 ms 发出一次滤波目标，PD 按模拟传输延迟接收 |
| Planner 和 ToF 接口 | 10 Hz | 每 5 次低层动作决策一次 |

低层观测为 438 维，含 5 个曲线控制点、相位、16 帧关节与姿态历史、15 帧动作目标历史以及指令足距和编码器正解足距。每个 Actor 输出 12 个归一化腿关节目标。后轮仅施加被动阻尼。动作参考用于训练打分，策略输入不含动作表和球的真值。上层传感器接入见 [ONBOARD.md](docs/ONBOARD.md)。

## 独立评估

在同一 Python 环境中指定完整的三技能快照。以下以新版第 23,000 轮为例。比较微调前后的不同轮次时只替换快照，保持评估参数不变。每个技能左右各 64 次，共 384 个首回合。

```bash
CKPT=runs/50-recovery-realign/milestones/update_0023000
for dr in deploy-wide deploy-wide-slick deploy-wide-grip; do
  python scripts/eval.py --checkpoint-dir "$CKPT" --num-envs 48 --trials-per-side 64 \
    --seed 482901 --dr-preset "$dr" --save-traces || break
done

# 同一套新权重，改用旧分支的目标曲线，其他参数不动
python scripts/eval.py --checkpoint-dir "$CKPT" --num-envs 48 --trials-per-side 64 \
  --seed 482901 --dr-preset baseline --save-traces --baseline-curves
```

`--dr-preset baseline` 选择随机化范围，`--baseline-curves` 单独切换目标几何。比较新旧分支时，应在新分支使用旧目标曲线，固定训练预算、评估种子、环境数和资产，并核对输入。新曲线上的分数单独报告。每次的 `summary.md` 都会标注所用曲线。

`report.json` 的 `overall.deployment.ready_pass` 统计动作、拦截、朝向及末秒支撑、机身速度与驱动约束同时满足的回合。`ready_without_limits` 进一步要求全回合未触及模型力矩或转速上限。查看 `table` 分方向结果和 `dr_bins` 分延迟、摩擦统计，避免平均值掩盖某一技能的失败。旧版没有的指标不能当作零分。导出与回放见 [低层接口](docs/ONBOARD.md)。

无球评估只能验收低层动作，真实拦截率需有球闭环验证。工程与验证细节见 [KEEPER.md](docs/KEEPER.md)。第三方资产见 [THIRD_PARTY.md](THIRD_PARTY.md)。
