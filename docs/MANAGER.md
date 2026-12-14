# 从任务注册读到一次守门

本分支使用 Isaac Lab 3.0 的 `ManagerBasedRLEnv`。在[部署环境](../SERVER_REPRODUCTION.md)设置好 `KIT_PY`、`SHOUMEN_T1_URDF` 后，从当前项目根目录运行。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$KIT_PY" scripts/list_envs.py --keyword Shoumen
```

## 先看这四处

1. [注册表](../src/shoumen/tasks/manager_based/goalkeeper/__init__.py)定义 12 个 Gym 任务。技能有 Sidestep、Dive、Jump 和 Skills 四种选择，分别注册 Newton 和 PhysX。另有 Newton 三技能回放、关节检查、球场 Planner 和自视角深度 Planner。
2. [环境配置](../src/shoumen/tasks/manager_based/goalkeeper/goalkeeper_env_cfg.py)把场景、传感反馈和各管理器接在一起。[运行环境](../src/shoumen/tasks/manager_based/goalkeeper/goalkeeper_env.py)创建同一场景的 T1 关节对象，预热 500 个物理步后保存复位状态。每个环境有自己的机器人和关节。
3. [mdp](../src/shoumen/tasks/manager_based/goalkeeper/mdp)按动作、指令、观测、事件、终止、奖励划分。按行复位时只重置选中环境。一次窗口内只读取一次终态，先把终态和终止原因交给评分及采样器，再返回已重置环境的下一帧观测。
4. [训练入口](../scripts/train_native.py)在 Kit 内调用 [RSL-RL 采样器](../src/shoumen/rsl_runner.py)。训练、回放、独立评估共用任务注册、机器人模型、控制周期和仿真反馈。

## 一次低层决策

| 位置 | 张量与行为 |
|---|---|
| CommandManager | 每个环境有 5 个三维控制点，展平为 `[N, 15]`。四次贝塞尔曲线描述两前脚中点。开合指令另行传递。 |
| ObservationManager | 策略组为 `[N, 436]`。grip 系列额外输入目标与当前前脚间距，为 `[N, 438]`。 |
| Actor / Critic | 两个独立的 ELU 网络，隐藏层 512、256、128。策略输出 12 维腿部动作，价值头输出 1 维。详见 [RSL-RL 配置](../src/shoumen/tasks/manager_based/goalkeeper/agents/rsl_rl_ppo_cfg.py)。 |
| ActionManager | 30 Hz 动作经参考姿态、滤波、关节限位和 PD 控制后施加。每个物理步重新计算力矩并限幅。车轮只施加阻尼。 |
| 终止与计分 | 1 kHz 解算，每三个控制窗分别执行 33、33、34 步。每回合最多 300 个控制窗。失败和时间截断分开记录。 |

直接通过 Gym 调用时，[SkillReward](../src/shoumen/tasks/manager_based/goalkeeper/mdp/rewards.py)按配置选择得分。奖励项先除以控制周期，抵消 Isaac Lab 的时间积分。RSL-RL 对有跨步状态的奖励先校验动作、仿真、观测和超时价值，随后在采样器中计分。独立评估用同一个 `score_window` 检查重置前的状态。在这两条路径中，环境只返回基础分，每个回合的计分器只推进一次。

## 训练和评估

[最短实测命令](../SERVER_REPRODUCTION.md)从零训练一次，再用不可变的里程碑评估。新目录默认每 250 轮保存，正常结束时另存最终轮。默认样本目标见 [rsl_budget.py](../src/shoumen/rsl_budget.py)。`--total-updates` 是绝对更新上限。4096 个环境由三个技能分用，24 步一次更新，总共 98,304 个控制样本，三个技能各分得 32,784、32,760、32,760 个。

使用 `--gui --view-skill all` 查看整个场景，或 `--gui --view-skill dive` 跟随侧扑组的一台机器人。训练入口只需选择一个显示模式。复用已发布的三技能里程碑时，先检查[奖励及控制器版本](../experiments/README.md)。已验证的旧控制器指纹可以用于冻结推理。续训严格检查来源和当前实现，禁止覆盖运行中的输出目录。

```bash
"$KIT_PY" tests/check_gym_tasks.py --physics newton --profile grip_v2
"$KIT_PY" tests/check_gym_tasks.py --physics physx
"$KIT_PY" tests/check_training.py --urdf "$SHOUMEN_T1_URDF"
"$KIT_PY" scripts/play.py --checkpoint-dir "$CKPT" --side alternate --seed 2718
```

## 一次高层决策

[Planner 的管理器](../src/shoumen/tasks/manager_based/goalkeeper/planner/planner_mdp.py)每 100 ms 处理一次决策，对应三个低层窗口。策略观测为 `[N, 205]`。动作共 14 维，包括技能选择、四个三维控制点的参数和目标前脚间距。第一个点由执行状态提供。技能权重冻结，高层 PPO 只更新规划策略和价值网络。

[深度任务](../src/shoumen/tasks/manager_based/goalkeeper/planner/relative_planner_env.py)使用头部标定和相对观测。选择 `--vision-mode relative-depth --require-depth-32 --planner-reward catch_v2` 时，10 Hz 深度帧先降采样到 32×32，经过 CNN 后与本体特征一起送入 GRU。启动需要与标定匹配的预测器和三个低层权重。该模式使用深度，不需要 RGB。短训能验证数据流与权重加载，扑救能力要通过独立射门评估。

## 读评估卡

按[本地汇总说明](EVAL_CARD.md)留出独立种子。先小批配对，检查输入、事件和采样时钟，再比较完整留出集。固定种子约束抽样的场景和控制扰动。GPU 接触解算在站立预热时仍可能产生微小差异，边界回合会翻转。对幅度小或方向相反的变化，先复跑同权重对照。需要回溯落地前后的动作时启用[高频诊断](EVAL_ALIGNMENT.md)，并检查卡片中的实际覆盖数。
