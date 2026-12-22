# 12/22 T1 自身视角 Planner

使用 `scripts/ego_planner.py`。它在原生 Newton 相对深度任务上安装正式段的原始 ToF 扰动、检测分批和编码器加陀螺仪低层反馈。原有 `scripts/planner.py`、manager 和任务注册保留。独立入口固定使用无界面、逻辑卡 `cuda:0`、`relative-depth`、`catch_v2`、全部技能、随机化、卷积前 32×32、每更保存。Actor 和 Critic 只看传感器和本地命令历史。仿真真值用于生成传感器、物理、奖励、结束判断与独立计分。

## 最少命令

分支发布后，用已有低层训练环境从新目录执行。新机器先按[环境安装](../SERVER_REPRODUCTION.md)准备 Python 3.12、Isaac Lab 3.0.0 和 Isaac Sim 6.2.0.0。使用有权访问资产的账户，在接受相关条款后运行 Kit。

```bash
git clone -b experiment/ego-planner --single-branch https://github.com/ChRis98Wang/shoumen.git
cd shoumen
KIT_PY=python
uv pip install --python "$KIT_PY" --no-deps -e .
```

`KIT_PY` 指向已激活的 Kit Python，也可设为该环境的可执行文件绝对路径。按[私有文件清单与生成命令](EGO_ASSETS.md)准备 `private/ego/low_level/{manifest.json,sidestep.pt,dive.pt,jump.pt}`、`private/ego/predictor.pt`、`private/ego/head_camera.json` 和 T1-V2 URDF 及网格。已有低层里程碑可直接传 `--low-level-dir`。USD 由 Kit 生成。仅从可信私有渠道取得检查点，运行目录含权重和标定副本，即使自定义路径也须私存。

```bash
CUDA_VISIBLE_DEVICES="" nice -n 15 "$KIT_PY" -B scripts/ego_planner.py train --smoke
CUDA_VISIBLE_DEVICES=0 "$KIT_PY" -u scripts/ego_planner.py train --num-envs 512 --tof-batch 256 --updates 2 --out-dir runs/planner/probe
CUDA_VISIBLE_DEVICES=0 "$KIT_PY" -u scripts/ego_planner.py train
```

第一条只使用 CPU，在实际入口检查资产，用一帧空深度跑 CNN、GRU、Actor/Critic、等待门控和三个低层前向。第二条是服务器短训，先检查两行指标、首更冻结验证和存盘。第三条从零初始化高层，沿用 SW 正式段批量和更新预算。三份低层与预测器始终冻结。默认从零的参数起点与 SW 历史起点不同。

## 参数和单卡调整

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--num-envs` | 5120 | 并行球场数 N，影响整批物理和深度图显存 |
| `--rollout-steps` | 16 | 每路连续 10 Hz 决策数 T，每更 N×T 个样本，缩短后更依赖价值估计 |
| `--tof-batch` | min(4096,N) | 一次加噪和检测的图像数，1 到 N，改变噪声抽样顺序，全量渲染规模仍为 N |
| `--seed` | 1044 | 训练种子，0 至 2147483647，独立 ToF 扰动流仍从 54672 开始 |
| `--updates` | 987 | 此次新增 PPO 更新次数。每更 81,920 个决策仅适用于默认 N、T |
| `--out-dir` | `runs/planner/ego` | 每次使用新目录，防止覆盖已有训练 |
| `--low-level-dir` | `private/ego/low_level` | 公司已有的三技能 grip_v1 / video_v1 里程碑目录 |
| `--predictor` | `private/ego/predictor.pt` | 冻结 pool32 CNN 与 4×52 GRU 的组合文件 |
| `--calibration` | `private/ego/head_camera.json` | 与预测器按原始字节配对的标定 |
| `--warm-start` | 无 | 仅载入高层策略、价值和探索参数，重建 Adam、计数和随机流，可换种子和 T |
| `--resume` | 无 | 从同种子、同 T 的完整 PPO 检查点恢复 Adam、计数与采样发生器，允许换 N。与热启动互斥 |
| `--smoke` | 关闭 | CPU 预检后退出，不建运行目录，不启动 Kit |

4090 先做上面的短训，再试 `--num-envs 2048 --rollout-steps 16 --tof-batch 1024 --seed 1044`，观察显存和每秒样本数后逐档调高。显存紧时先缩检测批次，再缩 N。多卡先每张卡运行独立单卡进程，分别指定可见卡、种子和输出目录。对齐有效样本预算比较，不能由回报或吞吐推断扑救改进。SW 的 12,160 MiB 分配预算、12,700 MiB 全卡停机保护和当日截止时间属于本机调度，未移植到服务器。短训和正式预算由操作者分别启动。

## 三种起点

从零只需上面的 `train`。两种加载均使用本地 `shoumen-planner-ppo-v1` 和 `weights_only=True`，核对网络、传感器及低层权重摘要。公司自行训练的低层若摘要不同，请从零训练高层。新文件续训要求相同 ToF 批次和相机协议。旧版检查点未记录相机覆盖，预检会标记 legacy_profile_unverified，须另查来源。恢复时重建物理回合、轨迹缓冲与 ToF 课程，无法逐帧续接仿真。

```bash
"$KIT_PY" scripts/ego_planner.py train --warm-start private/ego/latest.pt --seed 1045 --out-dir runs/planner/warm
"$KIT_PY" scripts/ego_planner.py train --resume private/ego/latest.pt --updates 100 --out-dir runs/planner/continued
```

重建 **SW 当日正式段起点** 需要私下取得原 #283（`private/ego/baseline.pt`）和 #296（`private/ego/clock296.pt`）。下列脚本只接受源码中固定的两份 SHA-256，抽取 #283 的策略、价值及 Adam，保留 #296 的累计计数和 PPO 随机状态。#296 的策略未被采纳。新文件 `start.pt` 不覆盖原件。

```bash
"$KIT_PY" scripts/prepare_ego_start.py
"$KIT_PY" scripts/ego_planner.py train --resume private/ego/start.pt --out-dir runs/planner/tranche1
```

输出目录中的 `ego.json` 记录实际分批、种子和来源摘要，`run.json`、`launches/` 记录环境与源码，`latest.pt` 原子替换，`predictor.pt` 为冻结副本，`metrics.jsonl` 逐更记录 `updates`、`valid_ppo_samples`、`decision_counts`、`ppo.loss` 和首更验证。比较时先把检查点固定在私有目录，避免评估中途改变。

## 配对验收

```bash
CUDA_VISIBLE_DEVICES=0 "$KIT_PY" scripts/eval_ego_pair.py --baseline private/ego/baseline.pt --candidate private/ego/candidate.pt --out-dir runs/planner/ego_pair
```

两个种子共 512 球，同初态空门判定射正。读 `comparison.json` 的 `empty_on_target`、`fixed200` 和 `split_on_target`，逐球核对进球、保守扑救、跌倒与未决。内部 `play` 用 `--checkpoint` 指定高层、`--seed` 选择留出种子，`--reference` 读取同种子基线的重置与噪声归档。详见[配对评估](EGO_PAIRED.md)及[观测、更新、随机域与实测时间](EGO_CONTRACT.md)。

## 本次 CPU 验证

下列命令使用可信的 #588 文件。实际测试通过独立 Kit Python 执行，pytest 从已有测试环境加载。未启动 Kit、Newton 物理或 CUDA 训练。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
nice -n 15 "$KIT_PY" -B scripts/ego_planner.py train --smoke --resume private/ego/latest.pt
nice -n 15 "$KIT_PY" -B scripts/ego_planner.py train --smoke --warm-start private/ego/latest.pt --num-envs 8 --rollout-steps 4 --tof-batch 4 --seed 42 --updates 1
nice -n 15 "$KIT_PY" -B scripts/ego_planner.py play --smoke --checkpoint private/ego/latest.pt --seed 202612220 --out-dir runs/planner/dry
nice -n 15 "$KIT_PY" -B -m pytest -q -p no:cacheprovider tests/test_{ego_training,registration,relative_track,relative_memory,planner_ppo,planner_contact_timing,ego_fusion,front_pair,shot_reward,onboard,tof,ego_depth,planner_catch}.py
```
