# 用 50 Hz Keeper 训练 Dot 自视角 Planner

使用 `50-recovery` 的三技能和 `catch_v2`，移植自 `experiment/ego-planner` 的 ToF 随机化、分批检测、PPO 检查和配对评估。默认从零初始化高层。底层权重、相机标定、预测器和训练记录均留在运行机器上。

## 实机门框与旧权重迁移

针对 1.80 × 1.20 m 球门，`bash scripts/ego_fast.sh goal180` 自动选用新曲线、10 Hz 独立 ToF 曝光、50 Hz 决策和 500 Hz 物理。准备时间 100 ms，跳跃、侧移和侧扑分别看 340、360 和 400 ms 后的相对位置。新感知默认存入独立目录 `private/ego-50hz-people-goal180`。旧权重可通过原来的入口做对照。

`goal180` 和 `goal180-full` 新训练（含 `--init-keeper-actor`）使用 `deploy-3kg`。每回合在原球场 `deploy` 基础上给 BASELINK 独立增加 0–3 kg，保留原摩擦、回弹和传感器设置。预检打印 `tracker_dr` 和 `payload_kg`。负载不进入策略观测。回放、`--warm-start` 和完整续训沿用检查点的原随机域。更换冻结底层后要新建高层训练，不能直接拿旧 Planner 的回放当作新组合的评估。

先按 [实机球门检查](../README.md) 验收三技能。两轮底层短训只检查迁移。把 `LOW` 设为实际验收后的新三技能里程碑目录，把 `RUN` 设为旧 Planner 的目录，`CAL` 设为与原权重匹配的相机标定。以下命令使用 Isaac Lab 3.1 环境，依次训练感知、检查资产、试跑两轮 PPO。

```bash
: "${RUN:?旧 Planner 目录}" "${CAL:?原标定 JSON}" "${LOW:?已验收的 goal180 三技能目录}"
bash scripts/ego_fast.sh goal180 prepare --calibration "$CAL" &&
trial=(--low-level-dir "$LOW" --init-keeper-actor "$RUN/latest.pt") &&
bash scripts/ego_fast.sh goal180 smoke "${trial[@]}" &&
bash scripts/ego_fast.sh goal180 probe "${trial[@]}"
```

正式训练用 `bash scripts/ego_fast.sh goal180 train "${trial[@]}" --updates "$UPDATES" --out-dir "$OUT"`，设定新的输出目录和训练轮数。导入第 20,000 轮 Actor 时，程序核对相机标定、底层权重或三份迁移来源，只加载 Actor 和动作头，重新初始化 Critic、探索方差和 PPO 优化器。省略 `--init-keeper-actor` 会从零训练 Planner。使用其他感知目录时把 `--predictor` 和 `--calibration` 一起传给后续命令。手动使用其他入口时先设置 `export SHOUMEN_KEEPER_CURVE=goal180` 和 `export SHOUMEN_EGO_TIMING=reactive`。

### 高球出手、实际离地与地滚球抖动

两种入口都冻结底层和感知，按 50 Hz 决策，独立 ToF 曝光仍为 10 Hz。旧权重回放可用新增诊断。要让策略学到新动作，需在独立输出目录训练 Planner。已有匹配的感知时跳过 `prepare`。独立从零训练的三技能若与旧 Planner 没有可验证的迁移关系，去掉 `--init-keeper-actor`，保留新底层。

| 入口 | 准备时间 | 出手到 Jump 关键帧 | GRU 预测步 | 4 m 正向匀速预算 |
| --- | ---: | ---: | --- | ---: |
| `goal180` 默认 | 100 ms | 340 ms | 17 / 18 / 20 | 6.13–6.60 m/s |
| `goal180-full` 对照 | 200 ms | 440 ms | 22 / 23 / 25 | 5.20–5.53 m/s |

预算按标称 Jump 曲线、机身距门线 0.2 m、发球同时曝光、相机延迟 80–105 ms、前两帧命中并立即出手计算，未预留额外提前量。用 `bash scripts/ego_fast.sh goal180 budget` 复算。长准备对齐底层训练的 10 步，每个阶段都需使用 `goal180-full` 和匹配的感知，默认目录为 `private/ego-50hz-people-goal180-full`。两档的预测时刻不同，分开训练评估，禁止混用感知或直接换时钟回放。

- `--jump-timing` 用当前 Actor 的 Jump 均值曲线求拦截面 X，再用已补偿帧龄的三档预测估计过面时刻和 Y/Z。对高出侧扑上界至少 4 cm、仍在 Jump 范围内的可靠来球，在预计过面比关键帧晚 100 ms 至早 40 ms 的窗口监督 WAIT 或 Jump。目标是关键帧提前 20 ms，半个决策周期为边界。错选或等待时也能学习，部署时仍由 Actor 一次出手。训练日志 `jump_timing.due_waits` 与 `due_jumps` 的分母是 `due_frames`，按决策帧计数。
- 额外的高球奖励要求连续两次控制采样均无足部或其他部位触地，机身升高至少 6 cm，前足中点接近即将到达的高球。每球只给峰值增量，最高 0.25，失球或摔倒时撤回。仿真接触、球状态和关节真值仅用于奖励与评估。
- `--steady-roll` 在地滚球出手后分别检查两条前腿共六个关节的实测角和滤波前目标。20 或 40 ms 间隔的三个增量连续变向才计入，忽略 0.005 rad 以内的波动和首次触球冲击附近的窗口。各回合累计扣分不超过 0.15。底层关节控制和增益保持原值。
- 两项默认开启。固定随机种子、父权重、场景、训练预算和 ToF 随机化。先用 `--no-jump-timing --no-steady-roll` 作基线，再只开启一项做对照。保持旧的 `goal_aim` 与组合奖励一致。

带窗口回放会显示后足支撑、双前足中点高度、目标高度与关键帧时差。关闭窗口后自动生成 `analysis/summary.json` 和 `analysis/shots.json`。下面的 `OUT` 指向与该时钟、感知和底层匹配的 Planner 目录。

```bash
bash scripts/ego_fast.sh goal180 play --low-level-dir "$LOW" --checkpoint "$OUT/latest.pt" \
  --seed 202612220 --gui-speed 0.5 --out-dir "runs/goal180-play-$(date +%Y%m%d-%H%M%S)"
```

读 `summary.json` 的 `motion` 或配对评估 `comparison.json` 的 `motion.baseline` 和 `motion.candidate`。高球按空门进球时门线球心高度 ≥0.75 m 分组，与原来按发球目标高度 ≥0.40 m 的 `by_shot.high` 分开。先查 `high_skills`，再查已选 Jump 的 `rear_loaded_through_key`、`flight_by_key`、`jump.first_air_minus_empty_ms` 与 `jump.key_minus_empty_ms`。负值表示提前。离地须连续两次 50 Hz 采样没有支撑，目标时刻前记录截断或旧存档缺接地数据计入未知。地滚球对比 `rolling_q_reversal_rad` 与 `rolling_target_reversal_rad` 的 P90 和样本量，同时看出手、触球、进球和摔倒。

### 关注训练和评估中的三个问题

- **出手方向正确，落点仍有偏差。** 保留 205 维观测和 14 维动作。出手时按技能选择对应的预测时刻，将相对双前足中点的 Y、Z 反解为目标动作系数。仅对有效、接近拦截范围且无明显方向冲突的预测，给 Actor 均值头加入权重 0.01 的平滑 L1 损失。目标系数限幅至 ±0.99 后取反双曲正切。等待、锁定、无效和超出技能范围的目标不参与该项。训练日志 `goal_aim.usable` 是有效样本数，`command_vs_forecast_mae_cm` 依次记录横向与高度的指令误差，实际到位看回放。新曲线下启用技能选择的新训练默认加此项，在大球门入口关闭基础落点监督时同时传 `--no-goal-aim --no-jump-timing --no-steady-roll`。同时启用下文的 `--save-reward combined` 处理时序、解围和持续双足接触。
- **人头误检和遮挡。** 新走动行人数据使用完整 ToF 随机化。CNN 对可见人头附近最强的背景响应追加负样本损失，排除真球邻域。部分遮挡且仍有深度支持的球正样本加倍。GRU 对已交付的四帧历史中有行人遮挡的有效窗口加倍。人头和遮挡真值只用于离线监督和诊断。检查感知工作目录 `network/report.json` 中的 `people_no_ball.near_head`、`head_visible`、`people_partial_shot.recall5`，以及 `fit/result.json` 的 `near_occluded` 与 `near_unoccluded`。新入口核验 CNN 和 GRU 的训练标记、球门尺寸和时钟。
- **行人导致失救的具体环节。** 旧存档可用下方第一条命令复核。新门需重新运行同模型、同球路的无人和有人对照，再单独测有人无球误出手。把 `PAIRS` 指向原 `people_pairs.json`，`OUT` 指向已训练的新 Planner 目录。

```bash
"$SHOUMEN_LAB31_PYTHON" -B scripts/eval_ego_pair.py --summarize-people "$PAIRS"
tag=$(date +%Y%m%d-%H%M%S)
bash scripts/ego_fast.sh goal180 eval --low-level-dir "$LOW" --baseline "$OUT/latest.pt" \
  --people-ab --seeds 202612220 --out-dir "runs/goal180-ab-$tag"
bash scripts/ego_fast.sh goal180 no-ball --checkpoint "$OUT/latest.pt" --seed 8402 \
  --scenes 256 --output "runs/goal180-empty-$tag.json"
```

`comparison.json` 的 `people_ab.exposed_lost_saves` 只看出手前收到行人像素且失去确认扑救的球。用 `people.outcomes` 区分进球与未决，用 `commit_lost_by_gate`、`touch_lost` 和 `paired` 追查时差与空间偏差。配对差值按有人减无人计算，逐项报告双方都有测量的样本数。新门额外查看 `by_goal_region` 的两个上角。旧门 78 与 53 次确认扑救仅供历史参考。

## 看行人走动与抗干扰

桌面入口 `bash scripts/ego_lab31.sh play` 默认让每个场地出现一到两位行人。原来的命令和权重仍可用。加 `--no-people` 看空场。直接运行无界面的 `scripts/ego_planner.py play` 要显式加 `--walking-people`。原来的 `--people --no-walking-people` 仅合成静止或横移的 ToF 人形。

行人按独立随机种子沿有界曲线转向、迈步和摆臂。种子相同则运动可复现。GUI 与相机读取相同的 13 个椭球，曝光前按最近深度合成，随后加 ToF 噪声。行人能遮住球，不能碰球或碰机器人。人头标注只用于离线监督与诊断。若识别变化让机器人改了动作，触球后的球路仍可能不同。

在仓库根目录设置 `RUN` 指向冻结的 Planner 目录，`LOW` 指向实际配套的三技能目录，`CAL` 指向配套标定。复核用户报告的组合时使用 20,000 轮高层、35,000 轮底层，并确认 `SHOUMEN_EGO_TIMING` 与原训练一致。默认底层目录名称中的 30,000 不代表该组合。

```bash
: "${RUN:?请设置已冻结的 Planner 目录}" "${LOW:?请设置配套的底层目录}" "${CAL:?请设置相机标定}"
inputs=(--predictor "$RUN/predictor.pt" --calibration "$CAL" --low-level-dir "$LOW")
tag=$(date +%Y%m%d-%H%M%S)
bash scripts/ego_lab31.sh play "${inputs[@]}" --checkpoint "$RUN/latest.pt" \
  --seed 202612220 --tof-profile full --gui-speed 0.5 --out-dir "runs/play-$tag"
bash scripts/ego_lab31.sh eval "${inputs[@]}" --baseline "$RUN/latest.pt" --people-ab \
  --seeds 202612220 --tof-profile full --out-dir "runs/people-ab-$tag"
"$SHOUMEN_LAB31_PYTHON" -B scripts/probe_people.py --weights "$RUN/predictor.pt" \
  --calibration "$CAL" --checkpoint "$RUN/latest.pt" --walking-people --paired \
  --seed 8402 --scenes 256 --output "runs/no-ball-$tag.json"
```

- `--people-ab` 在同一份模型上配对清场和随机行人，默认完整 ToF。报告 `comparison.json` 的 `people_ab.all_on_target` 为全体射正，`people_ab.exposed` 只统计出手前实际收到行人像素的球。查看 `people_pairs.json` 中的曝光时间、方向变化、出手时差、新丢球及新增扑救。无球探针中 `paired.false_forecast_scenes` 与 `paired.false_commit_scenes` 分别统计错误预测和实际误出手。未加载 Planner 时只报告前者。
- 原配对评估默认两个种子，`--all-seeds` 覆盖 202612220 至 202612227，每个 256 球。用 `--candidate "$RUN/latest.pt" --candidate-gap-m 0.22` 代替 `--people-ab`，在同一策略上单独检查强制 22 cm 指令。它只改回放出手时的足距，不保证实测足距恰为 22 cm。
- 逐球查看 `submit_wait_ms`、`eligible_wait_ms`、`earliest_key_minus_empty_ms`、`abs_estimate_minus_empty_ms` 及 `unresolved_reason`。最早关键时刻是假设技能与目标不变，扣除首次可提交到实际出手之间的等待时间。真实收益仍要闭环评估。
- 只有干净的 10 Hz 深度存档和两份同标定 CNN 时，可用 `python scripts/inspect_walkers.py --frames depth_9311.pt --baseline old.pt --candidate new.pt --calibration "$CAL" --out-dir "runs/inspect-$tag"`。打开生成的 `Walkers.html` 对照目标与误检。行人叠加在旧深度帧上，此项只测检测器。

## 可选的 50 Hz 出手与训练奖励

`reactive` 在 10 Hz 相机曝光之间根据当前帧龄推进预测，50 Hz 检查是否该出手。仍需两帧独立有效观测。与 `fast10` 共用预测器，使用 100 ms 准备时间。每轮默认 80 次决策，保持 1.6 秒仿真时间，折扣和 GAE 按秒换算。标称相机延迟 105 ms、发球点距门线 4 m 时，侧移、侧扑、跳跃的轴向匀速预算约为 6.19、5.72、6.13 m/s。这是最早可出手的时序估算。

`--walking-people` 可用于采集和训练，约 70% 场地有行人，其余留空。已有 `fast10` 人形预测器可用于决策频率对照。若要新训行人版感知，放入独立目录，使用相同标定。下例先检查命令，正式采集时移除 `--dry-run`。更换感知模型后要重新验证同一底层下的高层策略。

```bash
P=private/keeper-walk-fast10
bash scripts/ego_fast.sh reactive prepare --walking-people --output-dir "$P" --calibration "$CAL" --dry-run
trial=(--low-level-dir "$LOW" --predictor "$P/predictor.pt" --calibration "$P/head_camera.json"
       --walking-people --init-keeper-actor "$RUN/latest.pt" --save-reward combined)
bash scripts/ego_fast.sh reactive smoke "${trial[@]}"
bash scripts/ego_fast.sh reactive probe "${trial[@]}"
```

`--init-keeper-actor` 要求匹配标定和 V4 输入输出。三份底层哈希需一致，或由新三技能快照记录的迁移来源逐一匹配原哈希。只复制策略均值网络与技能头。需从零训练时省略它。同一时钟和资产下更换奖励可用 `--warm-start`。严格续训使用 `--resume`，继承原奖励和行人配置。检查两轮 GPU 探测训练后再决定正式预算。

| `--save-reward` | 增量训练信号 |
| --- | --- |
| `timing` | 计划关键帧以提前 20 ms 为中心，σ 40 ms，峰值 0.50。提前和可避免的延迟成本上限为 0.12、0.40。实际前足中点另按 500 Hz 过面或首次触球的时间与空间误差评分，空间尺度 6 cm。 |
| `clearance` | 首次前足触球从 0.55 调至 0.30。首次触球 150 ms 后，减速最多 0.5，向前反弹 1，脱离门前危险区 1.5。后续失球或摔倒回扣。进球成本 4，摔倒成本 3.5。 |
| `capture` | 同一物理步检查双足几何、接触与相对速度。每环境每 30,000 控制步将持续时间目标从 4 ms 提高到 10、20、50、100 ms。 |
| `timing-clearance`、`combined` | 前两项组合，或三项全启用。 |

省略该参数保留原训练目标。旧 `--interception-reward` 单独使用。所有新奖励均在网络外计算。终场抱稳、100 ms 连续双足接触和确认扑救沿用原评分条件。设计理由见 [决策记录](adr/ego-reactive.md)。

## 人形干扰与快球训练入口

原入口保留旧配置。新入口 `scripts/ego_fast.sh` 默认启用人形干扰，按配置分开保存感知权重和 PPO 记录，拒绝在训练时误用未经人形训练的 CNN 或 GRU。低层仍是冻结的三技能，控制 50 Hz，物理 500 Hz。按相机实际能给出的**独立曝光**选择配置。

| 配置 | ToF 与 Planner | 准备时间 | 发出命令后到跳跃、侧移、侧扑关键点 | 两帧到齐后首次可提交的时刻，按曝光起点计 |
| --- | --- | --- | --- | --- |
| `standard` | 10 Hz | 200 ms | 440、460、500 ms | 200 或 300 ms |
| `fast10` | 10 Hz | 100 ms | 340、360、400 ms | 200 或 300 ms |
| `reactive` | 10 Hz / 50 Hz | 100 ms | 340、360、400 ms | 180、200 或 220 ms |
| `fast` | 25 Hz | 100 ms | 340、360、400 ms | 120 或 160 ms |

假定发球与第一帧同时，前两帧有效。相机延迟仍为 80–105 ms。25 Hz 下只有延迟恰好 80 ms 才能赶上 120 ms 的决策点，其余通常为 160 ms。四槽 GRU 只读取已交付帧，队列另外容纳 2 或 3 张在途图像。25 Hz 默认每轮采样 40 次决策，保持 1.6 秒，并按时间等效换算 PPO 折扣和 GAE 衰减。训练后仍要验证缩短准备期对低层跟踪和落地的影响。

在 4 m 发球、机身距门线 0.2 m、零曲线残差、105 ms 相机延迟下，侧移、侧扑、跳跃的标称轴向速度预算分别为 `standard` 4.72、4.43、4.64 m/s，`fast10` 5.44、5.06、5.36 m/s，`fast` 6.90、6.33、6.86 m/s。计算用发球点到标称前脚中点拦截面的距离除以最早决策时间与技能关键时长之和。球按匀速直线运动，忽略丢帧、推理开销、选错技能和跟踪误差。采样器的 4–8 m/s 只表示初始朝门速度分量的范围。实际扑救能力看配对评估的 `on_target_by_launch_axial_m_s`，每档宽 1 m/s。

在已配置好下节环境、标定和默认三技能的训练机上，按以下顺序试 10 Hz 设备。先审查采集计划，正式构建时去掉 `--dry-run`。各阶段都用同一个时钟。若只算时间预算，安装了 PyTorch 的项目环境即可。

```bash
mode=fast10
bash scripts/ego_fast.sh "$mode" budget --launch-x-m 4
bash scripts/ego_fast.sh "$mode" prepare --calibration runs/calibration/head_camera.json --dry-run
bash scripts/ego_fast.sh "$mode" prepare --calibration runs/calibration/head_camera.json
bash scripts/ego_fast.sh "$mode" smoke --interception-reward
bash scripts/ego_fast.sh "$mode" probe --interception-reward
```

确认两轮探测训练中存在有效预测，三个冻结技能和感知模型均保持不变后，可启动独立高层训练。下面的无球测试前半段不加载策略，统计检测与预测。加上 `--checkpoint` 则同时统计固定站姿下每场第一次非等待命令，见 `scenes_with_false_commit` 和 `first_skill`。它不下发动作。

```bash
bash scripts/ego_fast.sh "$mode" no-ball --seed 8402 --scenes 256
bash scripts/ego_fast.sh "$mode" train --interception-reward
bash scripts/ego_fast.sh "$mode" no-ball --seed 91467 --scenes 256 \
  --checkpoint "runs/planner/ego-50hz-people-$mode/latest.pt"
```

采集、训练和评估的 Python 入口也可在启动前设置 `SHOUMEN_EGO_TIMING`。未设置时使用 `standard`。新入口的配套模型目录为 `private/ego-50hz-people-$mode`（`reactive` 使用 `fast10` 目录），不会自动覆盖旧模型。配对评估仅比较同配置和同预测器的两份策略，跨配置试验按相同留出种子分别评估。人形比例、无球负样本和留出指标见本文末尾。

## Isaac Lab 3.1 服务器启动

在 `50-recovery` 的仓库根目录执行。使用 Python 3.12、Newton 1.9 XPBD 和独立 URDF 导入器，训练、采集、配对评估均可无界面运行。旧的 3.0 Kit 环境可以保留。只迁移自视角 Planner，低层训练继续用原环境。

1. 准备 `uv`、可用的 CUDA GPU、T1-V2 URDF 及配套网格。设置 `SHOUMEN_T1_URDF` 或使用仓库内的 `.cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf`。在新工作树中复制旧版的 `T1_Keeper_Motions.zip` 或 `incoming/keeper_v1.npz` 到相同位置，动作文件及其父目录不能用软链接。
2. 首次安装运行 `bash scripts/setup_ego_lab31.sh`。它从官方 v3.1.0 标签创建 `.runtime/isaaclab-3.1.src`，通过上游锁文件安装到 `.runtime/isaaclab-3.1`，包含 Torch 2.11.0+cu130、Warp 1.20.1。保留两个目录。可用 `--source /path/to/IsaacLab` 从带 v3.1.0 标签的本地 Git 仓库克隆。脚本拒绝覆盖已有目录。
3. 已有匹配环境时跳过安装，设置 `export SHOUMEN_LAB31_PYTHON=/path/to/venv/bin/python`。启动脚本从源码加载 Shoumen，勿在 3.1 环境执行 `pip install -e .`，根项目的依赖仍服务于 3.0 低层训练。

以下示例复用原第 1000 轮训练的三份 50 Hz Actor、CNN、GRU、相机标定和采样设置。把 `OLD` 指向实际含 `run.json`、`launches/`、`predictor.pt` 的目录。原记录里的底层路径已移动时，在 `args` 里追加 `--low-level-dir` 和实际路径，仍会校验哈希。

```bash
(
  set -e
  P=/home/agiuser/hometrain/shoumen/runs/planner
  OLD="$P/ego50-selection"
  NEW="$P/ego50-lab31"
  args=(--assets-from "$OLD" --interception-reward)
  bash scripts/ego_lab31.sh smoke "${args[@]}"
  bash scripts/ego_lab31.sh probe "${args[@]}"
  bash scripts/ego_lab31.sh train "${args[@]}" --updates 1000 --out-dir "$NEW"
)
```

- `smoke` 在 CPU 上检查资产、网络和 3.1 场景配置。核对 `start_update=0`、`headless_config_checked=true`、`clock_hz=[10,50,500]`，确认冻结底层与预期轮次一致。
- `probe` 默认使用 128 个环境、ToF 批大小 128、每轮 16 次决策，强制只做两轮 GPU PPO。默认输出到独立的 `runs/planner/ego31-probe-*`。两轮中需有有效检测和预测，首轮需通过冻结检查，并写出 `latest.pt`。失败会返回非零状态，示例中的正式训练随即跳过。
- `train` 使用新的输出目录，重新初始化高层，不加载短训权重。可用 `CUDA_VISIBLE_DEVICES` 选择物理卡。显存不足时可先减小 `--tof-batch`，再调整 `--num-envs`。若从未训练过高层，可省略 `--assets-from` 并分别指定底层、标定与预测器。单独构建感知用 `bash scripts/ego_lab31.sh prepare`。

新环境保留 2 ms 物理步、每步外部关节控制、35 次 XPBD 迭代和回弹。启动时校验 T1 布局、接触力缓冲区与每个球场的 288×190 轴向深度图。Newton 使用 Warp 相机，回合部分复位时只更新指定球场。每次高层决策校验 50 个物理步，每轮 16 次决策应记录 `lab31.physics_ticks=800`。同一日志还记录采样耗时 `collect_ms`、每秒高层样本量 `planner_samples_per_s`、更新耗时 `ppo_ms` 和 PyTorch 分配峰值 `peak_torch_mib`。峰值未包含全部 Newton 和 Warp 显存。

跨版本比较时两份快照都在 3.1 上重新跑[有球配对评估](#有球配对评估)，用 `bash scripts/ego_lab31.sh eval` 替换下文的 `python scripts/eval_ego_pair.py`。在相同射门和传感器扰动下比较扑救、前足触球、持球、摔倒和时差。短训的成功仅验证训练流程。

### 预检提示缺少 `mujoco._specs`

Lab 3.1 加载 Newton 的 `Articulation` 时也会导入 MuJoCo 执行器桥。即使使用 XPBD，缺少二进制绑定也会让场景创建失败。安装检查和 3.1 预检会实际导入该绑定和关节类。预检只读取环境，不会安装软件。

如果缺少 `mujoco._specs` 或报告 `mujoco-core` 版本不匹配，在使用该环境的任务退出后，按 [Isaac Lab v3.1.0 锁文件](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/uv.lock) 修复这三个包。已有环境时先将 `SHOUMEN_LAB31_PYTHON` 指向实际解释器。

```bash
PY="${SHOUMEN_LAB31_PYTHON:-$PWD/.runtime/isaaclab-3.1/bin/python}"
uv pip install --python "$PY" --reinstall --no-deps \
  mujoco==4.1.0 mujoco-core==4.1.0 mujoco-studio==4.1.0 &&
"$PY" -I - <<'PY'
import mujoco._specs
from isaaclab_newton.assets.articulation import Articulation
print("MuJoCo and Newton OK", Articulation.__name__)
PY
```

验证成功后重跑原命令，已有的回放目录需要更换新名称。若后续仍报错，查看最早的导入异常，末尾的 `Could not import module for backend 'newton'` 也可能来自其他依赖。

## Isaac Lab 3.0 兼容入口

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

- 默认配置的 ToF 和 Planner 为 10 Hz，每次决策覆盖 5 个 50 Hz 控制周期，每周期 10 个 500 Hz 物理步。跳跃、侧移和侧扑使用的预测时刻由技能关键步加准备期决定。预测器按 22、23、25 个控制步输出，即 440、460、500 ms。旧 30 Hz 预测器会被拒绝。
- 高层使用机身视角深度、IMU、关节反馈以及本地历史与命令状态。球真值用于生成仿真图像、监督标签和环境评分，不进入策略输入。高层每次输出一个技能选择和 13 维连续指令，含双前足距离。预测或执行条件不满足时等待。
- PPO 期间冻结检测器、预测器和三份 438→12 底层 Actor。球场采用 `deploy` 或大球门的 `deploy-3kg` 并叠加 Dot 的 ToF 扰动。底层训练历史与当前球场随机域分别记录。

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

## Isaac Lab 3.1 桌面回放

在有 X11 或 XWayland 显示的本机桌面终端运行。先准备好上面的 3.1 环境、机器人网格和 Keeper 动作先验。已在使用 `scripts/ego_planner.py play` 时，加 `--gui` 即可开窗。下面的 3.1 快捷入口 `play` 默认开启窗口。

```bash
ROOT=/home/agiuser/hometrain/shoumen
RUN="$ROOT/runs/planner/ego50-lab31"
LOW="$ROOT/runs/50-recovery-realign/milestones/update_0030000"
# 如果已在另一个位置安装了匹配的 3.1 环境，设置 SHOUMEN_LAB31_PYTHON 指向其 Python。
bash scripts/ego_lab31.sh play --gui-env 0 --gui-speed 0.5 \
  --checkpoint "$RUN/latest.pt" --predictor "$RUN/predictor.pt" \
  --calibration "$RUN/calibration.json" --low-level-dir "$LOW" \
  --seed 202612220 --out-dir "$RUN/play-$(date +%Y%m%d-%H%M%S)"
```

将 `RUN`、`LOW` 和标定文件换成实际路径。如果原始训练目录里没有顶层 `calibration.json`，使用与预测器匹配的 `launches/<本次启动目录>/calibration.json`。直接调用 Python 默认无窗口。快捷入口加 `--no-gui` 也可无窗口运行，此时去掉 `--gui-env` 和 `--gui-speed`。

- **Auto next** 默认开启。每个球场只看首球，进球、跌倒、无效或回放到末帧后会自动切到下一球。第 255 号播完回到第 0 号，持续循环到退出。取消勾选可单球循环。
- 同一次运行复用该种子的 256 条已记录球路，循环播放不会再推进物理或追加存档。想看另一批球路时，把 `--seed 202612220` 换成 `--seed 202612221`，用新的输出目录启动。
- `--gui-env` 选择初始球场，范围 0 至 255。窗口中的 **Prev** / **Next** 切换球场，**Zoom keeper** / **Full pitch** 切换近景和全景，**Center** 重新对准球门。
- 空格暂停或继续显示，暂停后按句点键 `.` 前进一个 20 ms 控制帧。**Frame** 拖动到指定帧，**Replay** 回到发球，**Speed** 调整 0.1 至 1 倍速，实际帧率受机器性能限制。
- **Front touch** 的 L 和 R 分别表示该回合左、右前足是否曾经触球，来自 500 Hz 首触记录。两边都亮不能证明同时抱球。只显示首球，进球、跌倒或无效时截断。无效帧显示上一有效姿态并标注无效。
- 回放用独立的 Newton ViewerGL 窗口显示真实连杆和球的位姿。界面读取的世界状态仅用于显示。Planner 和 ToF 沿用原输入，保持原来的 256 路射门和随机化。轨迹采集期间即可观看，配对的空门流程不会替换窗口中的守门画面。
- 暂停与慢放只影响显示。轨迹写完后可以循环查看，按 Esc 或关闭窗口退出。提前关闭窗口时仍会完成原定的轨迹保存，请等命令返回。完整连杆帧仅在窗口打开时缓存于内存，磁盘归档沿用原格式。

## 有球配对评估

在同一套仿真环境中，选择两份固定的 50 Hz 高层快照。每个种子 256 个环境，各跑 6 秒，10 Hz 为 60 次决策，25 Hz 为 150 次。两组使用相同初始射门、相机和扰动记录，并通过空门对照筛选射正。结果见 `comparison.json`，分别看进球、触球、持球、摔倒及未决回合。低层无球命中率不能换算为扑救率。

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

## 人形干扰与无球误报

以下为旧版 `--people` 模式。桌面回放需加 `--no-walking-people` 选择旧版。按回合抽取空场 30%、单人 45%、双人 25%。人形由头、颈、躯干和四肢的椭球组成，头宽 16–22 cm，高位或低位，半数静止，半数横移。在场地坐标中采样，随实际相机外参、机器人位姿重投影。合成时逐像素取最近轴向 Z，然后加传感器噪声、空洞和丢帧，最后做 32×32 池化。人形只出现在 ToF 内，不参与球路、碰撞和计分，外部第三人称画面不会显示它们。人形位置和遮挡标签不进 Actor、Critic 或预测器。

感知采集时额外将约四分之一的有人场景设为无球，真球静置在镜头后方。无球帧使用全零热图，并屏蔽 GRU 回归。有人遮住球时，只统计未被占据且与球面深度相符的中心采样点。不足 4/9 个支持点的模糊遮挡帧不作正例。正常 PPO 和配对评估保留原发球分布。

**先重新构建 CNN 和 GRU。** 仅在训练 Planner 时加开关会继续使用原来的冻结预测器。示例假定已有同仓库的相机标定和默认三技能目录，构建前可加 `--dry-run` 核对路径。

```bash
P=private/ego50-people
bash scripts/ego_lab31.sh prepare --people --output-dir "$P" \
  --calibration private/ego-50hz/head_camera.json --work-dir runs/ego50-people-data
args=(--people --predictor "$P/predictor.pt" --calibration "$P/head_camera.json")
bash scripts/ego_lab31.sh smoke "${args[@]}" --interception-reward
bash scripts/ego_lab31.sh probe "${args[@]}" --interception-reward
```

检查 `runs/ego50-people-data/network/report.json` 的 `by_scene`。在独立验证种子上按 5 cm 内定位数减三倍误检数选择置信度阈值，人形模式扩展候选至 0.95。验证时同时看 `people_no_ball.false_alarm_rate`、`people_shot.recall5` 和 `clear_shot.recall5`。另可在装有 Newton/Warp 和 PyTorch 的环境中做无球 CPU 检查。

```bash
python scripts/probe_people.py --weights "$P/predictor.pt" \
  --calibration "$P/head_camera.json" --seed 8402 --scenes 256 --frames 10
```

探针使用固定站姿和平地，每个场景记录一次有无错误预测，包含最后一帧的投递延迟。未提供策略时只验证两帧物理预测门。使用同一预测器的两份高层快照可在 `eval` 加同一组 `"${args[@]}"`，在 `comparison.json` 查看 `split_on_target.people` 和 `clear_pitch`。换预测器后需要用新资产单独训练高层，分别在同种子下评估各自匹配的快照和预测器。不得把新 CNN 直接换入旧 GRU 包。旧的 field26 本地实验有独立的 50 Hz 曝光和 30 Hz 技能协议，不能直接载入本分支的 50 Hz 技能预测器。

### 复核历史 field26 第 2052 轮

`scripts/probe_field26.py` 在独立 CPU 进程中按原 50 Hz 曝光、10 Hz 发布和决策、30 Hz 技能时序执行一秒无球回放。`--compat` 指向归档运行时根目录，`--run-dir` 指向同时含有 `checkpoint.json`、`latest.pt` 和 `predictor.pt` 的归档。可用 `--confirm-detector` 检验同帧第二个 CNN 的否决效果。两者必须同时检出，且三维定位相距不超过 10 cm。原 GRU 始终读取原模型的点和描述子。这个选项仅用于对照，可能降低有球定位召回率。

```bash
python scripts/probe_field26.py --compat "$COMPAT" --run-dir "$FIELD26" \
  --calibration "$CAMERA" --confirm-detector "$DETECTOR" --seed 8402 --scenes 256
```
