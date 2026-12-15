# Intercept V2 本地训练

高层实验用特权球位和球速学习一次拦截，低层默认冻结 Grip V2。默认机载路径仍使用相对观测。新 Teacher 的检查点仅供仿真。准备工作参见[服务器环境](../SERVER_REPRODUCTION.md)。模型、训练权重、标定和本地缓存不随 Git 分发。

## 启动与续训

在项目根目录使用 Isaac Lab 3.0 与 Isaac Sim 6.2 的配套 Python。默认低层目录为 `runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910`，包含 manifest.json、sidestep.pt、dive.pt 和 jump.pt。它沿用 video_v1 先验。其他兼容的 Grip V2 目录可通过 `--low-level-dir` 指定。

```bash
py=.runtime/isaaclab-3.0-kit/bin/python
"$py" -u scripts/intercept.py train
```

默认在 cuda:0 启动 1024 个环境，种子 1044。每批 32 步，累计 1000 万个有效 10 Hz 转移。每 25 轮和正常退出时写入 `runs/planner/intercept_v2/latest.pt`。中途按一次 Ctrl+C 会在本次更新完成后保存。可按需使用以下独立命令。

```bash
# 相同配置续训。PPO 计数延续，仿真从新回合开始
"$py" -u scripts/intercept.py resume

# 200 球空门对照，默认留出种子 482901
"$py" -u scripts/intercept.py eval

# 另开一组固定发球分布的消融实验
"$py" -u scripts/intercept.py train --uniform --out-dir runs/planner/intercept_uniform

# 仅 CPU 短测，需已转换的 T1 USD 缓存
"$py" -u scripts/intercept.py smoke
"$py" -B tests/check_intercept.py
```

可用 `--num-envs 512` 降低显存需求。续训保持并行数、设备、种子、rollout 长度和采样分布一致。`--updates N` 表示本次追加 N 次更新，`--ppo-samples N` 表示累计预算。检查点携带策略、优化器、采样生成器、课程状态以及低层和训练协议指纹。运行目录中的 run.json、launches 和 metrics.jsonl 分别提供生效配置、源码与每轮数据。

## 模型与训练

注册 ID 为 `Shoumen-Goalkeeper-Intercept-T1-Newton-Direct-v0`。与 [paper](PAPER_PLANNER.md) 并存。

| 项目 | 实现 |
| --- | --- |
| Teacher 输入 | 论文路径 205 维，加初始固定坐标系球速 3 维、左右前足位置 6 维，共 214 维 |
| 策略 | Actor 和 Critic 独立，均为 256、128 两层 ELU。技能分支含等待、侧移、侧扑和跳跃 |
| 非等待指令 | 每技能各有 12 维曲线和 1 维闭合足距的连续分布，以及 0、1、2 三档额外启动延迟。动作末列为延迟，共 15 维 |
| 时机 | 每球首次提交即锁定。低层以 30 Hz 运行，准备 6 步。侧移、侧扑、跳跃分别在提交后第 14、15、13 步加所选延迟到达关键点 |
| 奖励 | 沿用 [catch_v2](../src/shoumen/learning/shot_reward.py) 实测接近、前足触球、双足接触和持球奖励，进球和摔倒扣分 |
| 辅助监督 | 共享 Actor 特征预测未来第 13 至 17 个控制窗的球心。使用实际未来帧计算 SmoothL1，系数 0.1。碰到机器人、跨回合、无效或 rollout 外的目标均屏蔽 |
| 采样 | 按落点横向、滚地或高度、球速分 18 桶。每次重置从 4 个候选中挑选。均匀概率占一半，另一半按各桶进球或摔倒率的滑动均值分配。发球目标只用于分桶 |
| PPO | 全部有效步计算 GAE 和价值损失。仅允许决策的帧参与 Actor 优势标准化、策略损失和熵。主动等待仍学习技能概率，连续动作和延迟的对数概率仅随提交计入 |

## 可选的低层修正与蒸馏

先按 [Grip V3](GRIP_RESIDUAL.md) 训练并独立评估足距与恢复残差。选好并固定残差检查点后另开一组 Teacher 训练。在同一次实验的 train、resume、eval 和学生训练中均传入同一文件。请勿使用仍在改写的残差检查点。

```bash
"$py" -u scripts/intercept.py train --residual runs/grip_residual/u13910/latest.pt \
    --out-dir runs/planner/intercept_with_grip
```

低层恢复头使用动作执行后的实际状态，没有单独的随机恢复状态库。训练环境使用无球名义动力学。完成 Teacher 验收后再按[学生训练说明](INTERCEPT_STUDENT.md)蒸馏。学生使用 205 维相对观测，仍需原感知权重和标定，15 维输出尚未接入旧机载控制端。

## 合理比较

先用 `bash scripts/train_paper_planner.sh train` 训练论文基线，随后用相同的评估脚本。

```bash
"$py" -u scripts/intercept.py eval --paper --out-dir runs/planner/paper_ball_grip_v2_u13910
"$py" -u scripts/intercept.py eval --out-dir runs/planner/intercept_v2
```

评估禁用自适应采样。比较同样本预算、配对训练种子及相同留出种子的结果。检查 `runs/eval/intercept_*/report.json` 的 fixture_sha256 和 on_target 一致。每个球先在空门场景重放。射正且机器人触球、清球、未摔倒也未失球才记为扑救。末帧持球或末三窗速度不超过 0.05 m/s 时球需完整留在门前，出界亦可记清球。超时未解决仍计入射正分母。存在无效回合或无射正时不报扑救率。详见 shots.csv、empty_goal.json 和 evaluation.json。论文基线与新任务的观测、动作和奖励均有差异，要归因某一模块需另外做单因素消融。
