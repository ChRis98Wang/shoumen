# EGO Planner 配对首球评估

按[服务器环境说明](../SERVER_REPRODUCTION.md)准备 Isaac Lab、Newton 与 T1-V2。将获准使用的高层基线和候选权重分别放在 `private/ego/baseline.pt` 与 `private/ego/candidate.pt`。两者须使用同一份冻结的三技能低层、32×32 CNN/GRU 预测器及其配套的头部相机标定。资产要求见 [EGO 资产](EGO_ASSETS.md)。

从仓库根目录运行以下命令。可用 `--low-level-dir`、`--predictor` 和 `--calibration` 指定其他位置，`--out-dir` 使用新的目录。

```bash
KIT_PY="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
OUT=runs/planner/ego_pair
"$KIT_PY" -B scripts/eval_ego_pair.py \
  --baseline private/ego/baseline.pt \
  --candidate private/ego/candidate.pt \
  --low-level-dir private/ego/low_level \
  --predictor private/ego/predictor.pt \
  --calibration private/ego/head_camera.json \
  --out-dir "$OUT"
```

评估固定使用留出种子 `202612220`、`202612221`，每个种子各 256 个独立场地，每个场地取第一球，最长跟踪 6 秒。基线先运行守门与空门，候选再重放同一组发球、仿真重置张量和逐决策随机状态。空门保留相同球场与材料，把守门员移出门前并发送零动作。高层策略确定性出手，使用 10 Hz 的 288×190 ToF，低层使用 30 Hz 的编码器、倾角和机身角速率积分。记录的仿真真值用于配对审计与离线计分。

空门发生整球过线进球时，记作射正。保守扑救要求射正、在进球前触机、无进球与摔倒或无效状态，并在跟踪期末观察到持稳、球停在门线前，或球明显远离球门。其余球保留具体结果及未决状态。跌倒计事件，可能与进球重叠。高球按发球目标高度至少 0.40 m 划分，可同时属于左右组。固定 200 球取第一个种子的前 200 个场地，按发球顺序计算。

`comparison.json` 汇总两组的共同射正分母、逐球变化、固定 200 球和左右及高低分组。每个种子目录记录两条启动命令及权重 SHA-256。各臂的 `analysis` 目录包含逐球 `shots.json`、汇总 `summary.json` 和重置及随机流校验 `pair_checks.json`。

已有 NPZ 轨迹可在 CPU 上重新评分。候选目录没有空门臂时，第二个参数提供同种子的基线目录。

```bash
PYTHONPATH=src "$KIT_PY" -B -m shoumen.ego_score \
  "$OUT/202612220/candidate" "$OUT/202612220/baseline" \
  --output "$OUT/202612220/rescore"
```

## 2026-12-22 冻结协议参考结果

以下数字来自已完成的原始仿真归档。迁移后以 NumPy 重放两个种子下的四份记录，三个 JSON 评分文件均逐字节匹配原件。本次迁移的验证覆盖离线评分。

| 检查点 | 配对射正 | 保守扑救 | 进球 | 摔倒事件 | 未决 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基线 #283 | 509 | 65（12.77%） | 336 | 24 | 84 |
| 短训候选 #296 | 509 | 76（14.93%） | 339 | 24 | 70 |

#296 多扑救 11 球，也多失 3 球，低右分组退步。原实验据此保留 #283 作为后续训练来源。
