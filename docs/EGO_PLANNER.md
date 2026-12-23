# 用 50 Hz Keeper 训练 Dot 自视角 Planner

使用 `50-recovery` 的三技能和 `catch_v2`，移植自 `experiment/ego-planner` 的 ToF 随机化、分批检测、PPO 检查和配对评估。默认从零初始化高层。底层权重、相机标定、预测器和训练记录均留在运行机器上。

## 服务器启动

在仓库根目录沿用[底层训练环境](../SERVER_REPRODUCTION.md)，需要 Isaac Lab 3.0.0、Isaac Sim 6.2.0.0、Newton、可用的 CUDA 卡和 T1-V2 资产。脚本先读 `SHOUMEN_ISAACSIM_PYTHON`，其次查找 `.runtime/isaaclab-3.0-kit/bin/python`，最后用当前环境的 Python。机器人路径沿用 `SHOUMEN_T1_URDF`。

默认读取 `runs/50-recovery-realign/milestones/update_0030000`，可用 `--low-level-dir` 指定其他归档。目录中应有同一轮的 `manifest.json`、`sidestep.pt`、`dive.pt`、`jump.pt`。启动前检查 50 Hz、`keeper_v1`、三技能 438 维输入及模型指纹。

建议先跑两轮确认显存、首轮冻结检查和日志，再用新的输出目录正式训练。已有配套预测器时会直接复用。以下示例选择物理卡 0。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_ego_50hz.sh \
  --num-envs 512 --tof-batch 256 --updates 2 --out-dir runs/planner/ego50-probe

CUDA_VISIBLE_DEVICES=0 bash scripts/train_ego_50hz.sh \
  --num-envs 2048 --tof-batch 1024 --updates 1000 --out-dir runs/planner/ego-50hz
```

`--tof-batch` 控制每批送入深度检测器的相机数量。训练默认每轮采样 16 次高层决策，每轮保存 `latest.pt`。输出目录还包含 `ego.json`、`run.json`、`metrics.jsonl` 和冻结预测器副本。若需比较多轮，请及时把各轮的 `latest.pt` 复制到不同文件。

## 首次构建感知模型

训练脚本在新训练缺少默认 `private/ego-50hz/predictor.pt` 时，先用四个独立种子采集深度，训练 32×32 CNN 和 4×52 GRU，在两个保留种子上报告近球预测误差。为采集数据和中间文件预留至少 5 GiB。报告在对应的 `runs/ego-50hz-*/fit/result.json`。检查有效预测数、中位误差和 P90，成功写出模型只说明格式和基本有效性通过检查。

优先用 `--calibration` 指定实测外参。未指定时依次使用 `private/ego-50hz/head_camera.json`、`runs/calibration/head_camera.json`，两者都缺失时生成带 `simulation_example` 标记的**仅供仿真**示例。预测器和标定文件按原始字节校验，换标定要重新构建配套模型。自备模型时同时传 `--predictor` 和 `--calibration`。

```bash
# 只列出构建步骤，不启动仿真
bash scripts/prepare_ego_predictor_50hz.sh --dry-run
# 已有配套模型时可只做 CPU 预检
bash scripts/train_ego_50hz.sh --smoke
```

## 时序和训练边界

- ToF 和 Planner 为 10 Hz，每次决策覆盖 5 个 50 Hz 控制周期，每周期 10 个 500 Hz 物理步。跳跃、侧移和侧扑使用的预测时刻由技能关键步加准备期决定。预测器按 22、23、25 个控制步输出，即 440、460、500 ms。旧 30 Hz 预测器会被拒绝。
- 高层使用机身视角深度、IMU、关节反馈以及本地历史与命令状态。球真值用于生成仿真图像、监督标签和环境评分，不进入策略输入。高层每次输出一个技能选择和 13 维连续指令，含双前足距离。预测或执行条件不满足时等待。
- PPO 期间冻结检测器、预测器和三份 438→12 底层 Actor。沿用高层球场的 `deploy` 随机域和 Dot 的 ToF 扰动。底层可来自 `deploy-wide`，其训练历史与当前球场随机域分别记录。

## 初始化和续训

下列四种选项互斥，省略时高层从零训练。所有训练都使用全新输出目录。

- `--assets-from` 指向旧训练目录，仅读取冻结资产和采样设置。用新目录从第 0 轮重新训练 Planner。
- `--init-dot-actor` 读取可信的 30 Hz Dot V4 高层训练快照，只导入 Actor 主干、技能头和连续动作均值头。Critic、探索方差、优化器、计数和环境重新初始化。
- `--warm-start` 从同配置 50 Hz Planner 加载策略和价值网络，优化器和计数从头开始。
- `--resume` 从本入口生成的 50 Hz 快照继续，恢复 PPO、采样与 ToF 随机状态和扰动进度，仿真重新开局。若快照旁有 `run.json`，自动沿用环境数量、种子、rollout 长度、ToF 批大小、底层路径以及本轮归档的 `predictor.pt` 和相机标定。显式参数优先，仍会核对资产指纹与训练配置。`--updates` 是新增轮数。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_ego_50hz.sh \
  --num-envs 2048 --tof-batch 1024 --updates 1000 \
  --resume runs/planner/ego-50hz/latest.pt --out-dir runs/planner/ego-50hz-more
```

### 中断后恢复

每轮在打印指标前保存 `latest.pt`。假设第 659 轮已完成，原训练目录为 `runs/planner/ego50-formal`，可先恢复到第 1000 轮。保持原训练的 Python、GPU 选择和机器人路径。运行前可在同一条命令末尾加上 `--smoke` 进行 CPU 预检，核对 `source_update`。

```bash
bash scripts/train_ego_50hz.sh --resume runs/planner/ego50-formal/latest.pt \
  --updates 341 --out-dir runs/planner/ego50-r659
```

环境会终止并复位出现无效物理步的并行环境。训练器在无效样本前截断该环境的 GAE，保留上一正常步的价值估计。PPO、首次推理复核和 `decision_counts` 只使用有效样本。`planner_decisions` 统计所有采样，`ppo_samples` 统计累计有效样本。`environment_metrics_mean` 仍是仿真器原始统计，可能包含异常终止。

查看 `invalid_transitions` 和 `invalid_fraction`。异常轮额外记录受影响的环境数 `invalid_lanes` 和最多 8 个从零开始的 [步序号, 环境序号] 示例 `invalid_step_lane_examples`。整批无效、计数不一致、无效样本未终止、策略输入或输出非有限时仍会报错。若无效率持续上升，需另查物理状态和传感器输入。

## 按来球奖励技能和方向

Dot 入口新训练默认启用。旧快照按原目标续训，显式加 `--selection-reward` 可以在新目录开启奖励，保留原高层权重、Adam、计数、ToF 进度、冻结技能和感知模型。开启后续训自动继承，不能直接切回旧目标。做对照时，从同一份原始快照分别加 `--no-selection-reward` 与 `--selection-reward`，其他参数保持一致。

```bash
bash scripts/train_ego_50hz.sh --resume runs/planner/ego50-formal/latest.pt \
  --selection-reward --updates 341 --out-dir runs/planner/ego50-selection
```

仅在有效出手时记一次分。每种技能使用出手前已送达的 ToF、IMU 和编码器融合预测，比较球与该技能关键步双前足中点命令范围的距离。范围由当前 Keeper 曲线和系数上下限计算，只代表指令可达范围，实际接触仍由物理仿真评分。

| 技能 | 从出手到关键步 | 横向绝对偏移 | 向上偏移 |
|---|---:|---:|---:|
| 侧移 | 460 ms | 8.5–25.3 cm | 4.5–9.5 cm |
| 侧扑 | 500 ms | 50.6–89.1 cm | 25.1–43.6 cm |
| 跳跃 | 440 ms | 4.5–31.1 cm | 67.4–97.4 cm |

- 每个预测点按到命令范围的轴向距离计算高斯分数，前后、左右、上下尺度为 30、18、18 cm。分数不超过 0.20 或预测已越过前足中点后方 7 cm 时，该技能匹配度为零。其余分数线性映射到 0 至 1。
- 技能奖励为 `0.24 × (所选匹配度 − 三者平均匹配度)`。三个时刻的预测都偏左超过 8 cm 或都偏右超过 8 cm 时，方向正确加 `0.18 × 所选匹配度`，反向扣同样的分数。方向不明确时方向项为零。两项相加最高 0.34。没有技能配额，也不要求左右各半。
- 为让很少采到的动作也能学习，在出手样本上额外优化三技能条件交叉熵和方向系数的单侧平滑损失，按最高匹配度加权。训练权重分别为 0.010、0.005。等待动作不参与，采样概率和部署动作接口保持一致。原 `catch_v2` 的进球、摔倒、前足接触和抱稳评分全部保留。

看 `metrics.jsonl` 时，`decision_counts.skills` 按等待、侧移、侧扑、跳跃排列。按窗口求和后用 `selection.matched / scored` 看有匹配范围的出手中选择最高匹配技能的比例。分别用 `correct_left / left_targets` 和 `correct_right / right_targets` 检查两个方向。分母为零时跳过。另看 `scored / commits`、`commits / eligible` 是否下降，避免只在简单来球上出手。用 `base_reward_mean` 比较原奖励，用配对评估核实扑救效果。

## 从零训练出手时机、左右方向与双前足包夹

已有训练目录时，先以 `--smoke` 检查资产。确认输出 `start_update=0`、`keeper-interception-v1`、三份底层的轮次和每轮样本数。正式启动时去掉 `--smoke`。如果旧目录名称不同，替换 `OLD`。

```bash
OLD=runs/planner/ego50-selection
NEW=runs/planner/ego50-intercept
bash scripts/train_ego_50hz.sh --assets-from "$OLD" --interception-reward \
  --updates 1000 --out-dir "$NEW" --smoke
bash scripts/train_ego_50hz.sh --assets-from "$OLD" --interception-reward \
  --updates 1000 --out-dir "$NEW"
```

`--assets-from` 使用旧目录中 `run.json` 记录的底层路径、归档预测器和标定，并逐项核对 SHA-256。旧目录的 `latest.pt` 不会读取或改写。沿用环境数、种子、每轮决策步数和 ToF 批大小。Actor、Critic、Adam、计数和相机扰动进度重新初始化。新训练中断后用 `--resume "$NEW/latest.pt"` 以及另一个新输出目录，自动继承奖励。旧快照续训保持原目标。

`--interception-reward` 显式启用以下三项，保留原有选择和结果奖励。Actor 和 Critic 共用原有的 205 维自视角观测，执行仍输出 14 维命令。

- **时机**。用出手前已经送达的观测和 440、460、500 ms 三个预测点估计球到达所选曲线关键点 X 平面的时间。时间误差和横向、高度偏差共同决定奖励，最高 0.20。超过 ±50 ms 后逐渐扣分，到 200 ms 饱和，提前最多扣 0.20，迟到最多扣 0.08。只有同一回合的上一次决策可出手却等待时才扣迟到分。缺少两次有效观测、过期或接近速度不可信的预测不计分。
- **方向**。每个有效出手样本及其左右镜像等权进入技能和方向辅助损失。反射球的横向坐标、关节、姿态和历史指令，保留曝光时龄和足距。PPO 概率、优势和价值回归只使用实际采样。
- **包夹**。每个控制周期按位置较差的一只前足算包夹质量。来球时和主动首碰后 100 ms 内可改善包夹。减速和持续接触分要求双前足当前同时受力，按 500 Hz 连续接触时长及球相对双前足中点的减速计分。每球只奖励联合得分的历史增量，合计最多 1.15。仿真球状态和接触信息仅用于环境评分，保持原有抱稳判据。

日志中 `timing.key_minus_estimate_ms` 为关键步减去预测到达时刻，负数表示早。配合 `timing.mean_abs_error_ms`、`scored / commits` 和 `late_exempt` 判断时机和覆盖率。`capture_reward_mean` 单列新增包夹奖励。`environment_metrics_mean` 中 `finished_bilateral_20ms`、`finished_bilateral_50ms` 和 `finished_bilateral_100ms` 统计有效结束回合的最大连续双足接触时长达标数，和 `finished_retaining_ball` 分开查看。

## 有球配对评估

使用同一 Kit Python，选择两份固定的 50 Hz 高层快照。每个种子 256 个环境，各跑 60 次决策。两组使用相同初始射门、相机和扰动记录，并通过空门对照筛选射正。结果见 `comparison.json`，分别看进球、触球、持球、摔倒及未决回合。低层无球命中率不能换算为扑救率。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_ego_pair.py \
  --baseline runs/planner/ego-50hz/latest.pt \
  --candidate runs/planner/ego-50hz-more/latest.pt \
  --out-dir runs/planner/ego-50hz-pair
```

默认 `--tof-profile light` 沿用轻扰动。加 `--tof-profile full` 使用训练末期 30% 轻扰动、70% 重扰动的采样分布。比较新旧策略时保持两侧的资产、扰动和射门一致。若资产在非默认目录，传入和训练一致的 `--low-level-dir`、`--predictor` 和 `--calibration`。

```bash
python scripts/eval_ego_pair.py --baseline "$OLD/latest.pt" --candidate "$NEW/latest.pt" \
  --tof-profile full --out-dir runs/planner/ego50-intercept-pair-full
```

在 `comparison.json` 的 `empty_on_target` 下，先比较 `conservative_save`、`goal`、`fall`、`unresolved` 和 `held_at_end`。再查进球前双足同时受力、连续 100 ms 受力及 `directions.left/right`。方向用空门轨迹在指令平面相对出手时前足中点和航向的左右偏差评分，排除中线 ±8 cm 和已过拦截面的球。`timing` 分别记录预测、关键步、前足首次进入目标 10 cm 范围相对空门或实际过面的时差，负数表示早。缺测只报告有效样本数，不能将触球或未进球直接计为扑救。
