# Grip V3 足距与恢复残差

可选的低层实验。保持三个 Grip V2 actor 冻结，用一份小网络修正输出。默认目录对应 `video_v1` 的第 13910 轮。若指定其他兼容里程碑，训练和评估需传相同的 `--low-level-dir`。原低层文件保持不变。

## 独立运行

在仓库根目录执行。每次更新需要完整一批动作和落地窗口，`--updates` 表示本次追加的更新次数。以下是起步预算，尚未验证收敛。

```bash
py=.runtime/isaaclab-3.0-kit/bin/python
out=runs/grip_residual/u13910
"$py" scripts/train_grip_residual.py --device cuda:0 --num-envs 576 \
    --updates 250 --recovery-steps 60 --out-dir "$out"
```

续训时沿用同一命令并加 `--resume`。脚本每次更新保存 `latest.pt`，包含残差、Adam、生成器、三个父检查点及残差源码的 SHA-256。采样从下一批新回合开始。运行信息和指标见 `run.json`、`metrics.jsonl`。训练和评估目录应分开。

```bash
"$py" scripts/train_grip_residual.py --device cuda:0 --num-envs 576 \
    --evaluate "$out/latest.pt" --seed 482901 --recovery-steps 60 \
    --out-dir runs/grip_residual/eval_482901
```

`comparison.json` 同批回放基线和确定性修正策略。九组各自记录总数、到达关键窗数量、双足姿态达标数量、足距与中点平均绝对误差、末秒站稳且朝向达标数量。误差只统计实际到达关键窗的回合，成功率使用全部回合做分母。双足达标要求左右顺序正确、足距误差不超过 3.5 cm，前后及垂直合成错位不超过 5.5 cm，侧移放宽至 9 cm。末秒连续 30 个控制窗必须符合现有四脚承重、身高、倾角、关节和朝向条件。短于 30 个恢复步时此项记为空值。正式验收仍需随机化、动态球和独立射正分母。

CPU 短测需本机已有转换好的 USD，可用 `--usd-cache` 指定缓存目录。

```bash
"$py" scripts/train_grip_residual.py --device cpu --num-envs 9 \
    --updates 1 --recovery-steps 6 --out-dir runs/grip_residual/smoke
```

## 控制及训练

- 每批环境数取 9 的正整数倍。每技能各分三联组，同组使用同一条随机中点曲线、方向和名义物理条件，间距依次为 20、25、30 cm。训练时的动作噪声各自采样。关闭物理随机化并移走球，便于对照。
- 输入保留低层 438 维反馈，间距指令和实测值先减 0.25 米再除以 0.05 米。拼接技能独热 3 维。Actor 和 Critic 各自用 128、64 两层 ELU。准备 6 步和动作 15 步使用六维前腿修正，幅度上限 0.12。随后从实际落地过程连续训练十二维恢复头，幅度上限 0.35。幅度单位是归一化动作。修正与原策略叠加后裁剪至 [-1,1]，继续使用原关节限位、低通及 PD。
- PPO 只对当前头生效的维度计算概率。动作期按中点与足距误差给分，距离核为 `1/(1+(e/s)^2)`，尺度分别为 10 和 2 cm，权重分别为 0.6 和 1。关键步对齐且左右顺序正确时足距核额外加权 2。原双足几何分乘 0.4。恢复期按 0.4 落地分、0.6 站姿分及 1.0 严格恢复且朝向达标计分。每步扣 0.02 倍残差输出平方均值，首次失败扣 3。物理自碰逐毫秒累计。各通道从第一次故障后屏蔽，有限任务末帧终止。出现无效物理步时拒绝当批更新。
- 可通过 `install_residual(env, checkpoint_path)` 在 Planner 环境创建后、首次重置前安装。该函数先检查父权重及源码指纹，再冻结组合好的三份控制器。该实验不改变原有机载接口。
