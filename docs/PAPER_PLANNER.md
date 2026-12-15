# 在 SW 本地训练球位真值 Planner

`Shoumen-Goalkeeper-PrivilegedBall-T1-Newton-Direct-v0` 是独立的 Newton 仿真任务。入口指定 `--vision-mode privileged-ball --planner-reward paper`。原有默认任务仍为 `relative-depth` 与 `catch_v2`。两套检查点分别验证观测、奖励和低层指纹，机载打包拒绝球位真值模型。

## 启动

```bash
cd /home/sw/shoumen
bash scripts/train_paper_planner.sh train
```

默认使用 `cuda:0`、1024 并行环境、每批 32 步、种子 1044 和累计 1000 万个有效 10 Hz 转移。高层用 PPO 更新，低层固定为 `runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910` 的三份 Grip V2 策略，沿用该里程碑已有的 `video_v1` 先验。训练高层不会改变低层先验。

| 目的 | 在项目根目录执行 |
| --- | --- |
| CPU 短测，单独建目录，4 个环境各 10 步 | `bash scripts/train_paper_planner.sh smoke` |
| 新训时减少并行数 | `NUM_ENVS=512 OUT=runs/planner/paper_512 bash scripts/train_paper_planner.sh train` |
| 从默认目录继续 | `bash scripts/train_paper_planner.sh resume` |
| 独立的 200 球诊断 | `bash scripts/train_paper_planner.sh eval` |
| CPU 验证六帧历史、局部重置、三档足距 | `.runtime/isaaclab-3.0-kit/bin/python -B tests/check_paper_planner.py` |

默认目录为 `runs/planner/paper_ball_grip_v2_u13910`，每 25 次更新和正常退出时保存 `latest.pt`。同时记录 `run.json` 与 `metrics.jsonl`。续训恢复策略、价值网络、Adam、采样生成器和计数，仿真从新回合开始。自定义启动时保持 `OUT`、`NUM_ENVS`、`LOW_LEVEL_DIR`、`SEED` 和 `DEVICE` 一致。用 `PPO_SAMPLES` 调整累计预算。CPU 检查使用本地已转换的 `.cache/isaaclab-newton-kit-t1-usd`，可用 `USD_CACHE` 指定缓存目录。

评估从 `latest.pt` 读取协议，默认使用留出种子 482901。查看 `runs/eval/planner_*/report.json` 的技能、提交时机、关键窗足距绝对误差、触球和进球计数。逐球和逐控制步分别在 `shots.csv` 和 `controls.npz`。该诊断没有空门对照。正式扑救率按 [同批 200 球及空门射正分母](../README.md#冻结高层与-200-球消融) 计算。

## 原论文与 T1 的实现

[Huang 等，IROS 2023，第 IV 节](https://hybrid-robotics.berkeley.edu/publications/IROS2023_Dynamic_Goalkeeper_RL.pdf#page=5) 用全局球位历史隐式估计球速和轨迹。这里按本地特权训练需求，直接取回合初始固定坐标系内的球心真值，省去相机、延迟和测量噪声。Actor 和 Critic 不接收显式球速、发球目标、未来落点或接触标签。仿真球速仅参与奖励和诊断。

- 每秒采样 30 次，每次高层决策取从旧到新的 6 帧。重置后只有末帧有效。每帧为球心 XYZ、有效位、12 个关节角、3 个姿态角及 12 个上次目标。再加前次技能独热编码 4 维、曲线参数 12 维、相位、指令和实测足距，合计 205 维。
- 每秒决策 10 次。14 维输出含技能编号、四个三维 Bézier 自由控制点及独立足距标量。站立时可等待，首次选择侧移、侧扑或跳跃时锁定技能、曲线和足距。T1 低层准备 6 步，动作窗 15 步。
- 式 (4) 和 (5) 在球距双前足中点不超过 0.30 m 时计分。球速严格为零得 1 分，实际中点接近球、目标中点接近球、控制点正则的权重分别为 0.6、0.2、0.2。每次决策累加三个有效控制窗内的分数，进球和摔倒终止。持球仅作诊断。
- T1 额外提供双前足中心三维间距。标量 `u ∈ [-1,1]` 映射为闭合目标 `d = 0.25 + 0.05 u` 米。改变间距时可保持中点轨迹不变。冻结低层根据指令和反馈输出关节动作。没有额外笛卡尔 PID，也没有给左右足各指定独立三维轨迹。

## 低层响应实测

CPU Newton、种子 1044、关闭随机化、移走球、每个技能固定名义中点曲线。下表为关键控制窗的实测足距，每格一个样本，单位为厘米。

| 技能 | 命令 20 | 命令 25 | 命令 30 |
| --- | ---: | ---: | ---: |
| 侧移 | 26.88 | 26.91 | 26.71 |
| 侧扑 | 20.46 | 24.39 | 28.49 |
| 跳跃 | 25.47 | 26.25 | 27.47 |

当前里程碑的侧移几乎不随命令变化，跳跃响应范围也偏小。要改善这两项，需要针对低层另做足距跟踪训练和独立评估。该测试只验证指令与响应，不能推断扑救率。
