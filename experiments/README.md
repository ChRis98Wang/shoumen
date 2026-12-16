> 本目录保留 30 Hz 历史实验。补丁的基准提交为 `45215de3`。50 Hz 训练请直接使用 [新入口](../README.md)，无需应用这些补丁。

# T1 底层策略复测

[安装运行环境](../SERVER_REPRODUCTION.md) 后，使用仓库的 `scripts/eval.py`。每组检查点应包含同一次更新的 `manifest.json` 和侧移、侧扑、跳跃三个权重文件。仓库不附带权重、机器人模型和日志。

## 先选与权重一致的代码

在项目根目录读取检查点的奖励指纹。把 `CKPT` 换成完整存档目录的绝对路径。

```bash
export CKPT=/path/to/milestones/update_0013000
export KIT_PY="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
export SHOUMEN_ISAACSIM_PYTHON="$KIT_PY"
export SHOUMEN_T1_URDF=/path/to/T1-V2.urdf
"$KIT_PY" -c 'import json,os,pathlib; print(json.loads((pathlib.Path(os.environ["CKPT"])/"manifest.json").read_text())["reward_profile_sha256"])'
```

| 协议 | 指纹前 12 位 | 准备方式 |
|---|---|---|
| 原始 grip_v2 | `3696baf166eb` | 直接在 main 运行 |
| 恢复 B | `14623fd901cd` | 在独立工作树应用 recovery_b.patch |
| 方向变换 C | `6cb7d2701cc0` | 先应用 B，再应用 canonical_c.patch |

前缀仅供识别。加载器检查完整 SHA-256、参考动作、动作缩放、资产、三个权重与发布清单。没有匹配项时回到训练源码核对。不要编辑存档里的哈希。

**B 或 C 才需执行以下准备。** 使用新目录，默认的主工作区和评估脚本都不变。示例中 `VARIANT=B`，C 存档改为 `VARIANT=C`。

```bash
VARIANT=B
TREE="../shoumen-eval-$VARIANT"
git worktree add --detach "$TREE" HEAD
cd "$TREE"
git apply --check experiments/recovery_b.patch && git apply experiments/recovery_b.patch
if [ "$VARIANT" = C ]; then
    git apply --check experiments/canonical_c.patch && git apply experiments/canonical_c.patch
fi
PYTHONPATH="$PWD/src" "$KIT_PY" -m pytest -q tests/test_grip_v2.py tests/test_frozen_tracker.py tests/test_recovery_variants.py
```

B 将末秒连续站稳和朝向的分值分开。原来的 1.25 分分为站稳 1.00 和持续朝前 0.25。恢复第 75 步后增加关节回正和保持站稳的逐步奖励，系数分别为 0.008 和 0.012，继续使用关键步与完成质量门控。C 在 B 上增加左右反射，侧移和侧扑统一为右侧策略坐标，跳跃统一为左侧。对实际指令方向的得分仍在仿真坐标下计算。两组均属实验快照，未设为默认值。这些差异用于匹配冻结模型，不包含特定工作站的父权重迁移脚本。

## 正式评估

```bash
OUT="$PWD/runs/eval/$(date +%Y%m%d-%H%M%S)"
"$KIT_PY" -u scripts/eval.py --checkpoint-dir "$CKPT" --urdf "$SHOUMEN_T1_URDF" \
    --device cuda:0 --num-envs 3072 --trials-per-side 2048 \
    --seed 482901 --save-traces --out-dir "$OUT"
"$KIT_PY" scripts/inspect_eval.py "$OUT"
```

每个方向 2,048 个回合，三个技能左右共 12,288 个。每个环境只取首回合，提前终止计入分母。查看 `summary.md`、`index.html` 与 `recovery.csv`。双前脚中点误差、15 步全程命中、足距、动作幅度、末帧恢复、末秒站稳和朝向应分别比较。综合通过门槛为每方向至少 75%，同时该方向平均跟踪误差不超过 18 cm。这是无球低层评估，没有测量守门扑救率。

默认开启训练域随机化。用相同权重、种子、批量和回合数，在新目录单独跑 `--no-pulse`、`--nominal` 或 `--dr-preset contact-low`、`--dr-preset contact-high` 可检查物理扰动影响。用 `scripts/compare_eval.py` 核对配对条件。压力测试结果单列。

## 对照实验

每次只变更一组奖励或策略接口，保留基线。记录 Git 提交、变更、父存档哈希、训练种子、有效样本数和重启边界。先跑单测和短训，再按同样样本预算、同一批留出指令评估。模型选择用过的种子只作对照，最终结论再用未参与选择的种子复核。

Tracker 增加了独立开关，默认的反馈噪声和延迟采样方式保持不变。冻结推理仅兼容已核对的旧控制器 `b54304183b15` 到 Tracker `9173a506ee2a` 这一对版本。训练续载与存档内部一致性仍严格匹配。对旧权重做单域消融时，报告中同时保留原控制器指纹与当前评估代码快照。
