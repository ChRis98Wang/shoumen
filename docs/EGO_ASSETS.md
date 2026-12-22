# Ego Planner 服务器资产

从仓库根目录运行命令。训练环境见 [服务器安装](../SERVER_REPRODUCTION.md)。通过获准的私有渠道取得权重、标定和参考文件，放入下表的仓库相对位置。保留原始文件字节。Git 只提交源码和说明。

| 默认路径 | 文件要求与来源 |
| --- | --- |
| `private/ego/low_level/manifest.json` | 冻结里程碑随附的 JSON。`skills` 含 `sidestep`、`dive`、`jump`，各条目的 `checkpoint`、`updates`、`sample_steps`、`seed` 须与对应权重一致。顶层 `updates` 为三个技能最小的更新数，`all_skills_at_update` 表示三者的更新数是否一致。保留原有模仿模式、动作尺度、版本指纹、奖励身份及迁移信息。 |
| `private/ego/low_level/{sidestep,dive,jump}.pt` | 同一里程碑的三个 PyTorch 检查点。这条启动路线要求 438 维输入、`grip_v1` 奖励及 `video_v1` 模仿模式。原实验取第 12,750 次更新，三个技能的种子依次为 41、42、43。 |
| `private/ego/predictor.pt` | 冻结的 PyTorch `fused.pt`，可用此文件名存放。包含 `relative-grip-cnn-v4` 的 52 通道 GRU、预报步 `13/14/15`、特征布局和标定摘要，内嵌 `axial-depth-min32-heatmap-v2` 的 CNN、阈值及归一化统计量。 |
| `private/ego/head_camera.json` | UTF-8 JSON。`translation_m` 是相机光心相对 BASELINK 的 XYZ 米值，`rotation_xyz_deg` 是 BASELINK 下按 USD `rotateXYZ` 表示的 XYZ 度值。每个字段是三个有限数值的数组。加载时叠加固定的光学坐标变换。原始 JSON 的 SHA-256 必须与预测器一致。 |
| `.cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf` 和 `.cache/assets/primebot-t1-urdf/meshes/` | 取上游已验证提交 `3a3a8b1bb31233f9add4362ccb9389821e85d86c` 的 URDF 和网格，保留文件名大小写及 URDF 中 `../meshes/` 相对路径。可用 `SHOUMEN_T1_URDF` 指向同一模型的其他本地位置。训练通过 Isaac Lab 从 URDF 生成 USD，需使运行时缓存目录可写。球、地面和球门由代码生成。见 [上游资产说明](../THIRD_PARTY.md)。 |

`video_v1` 参考已随源码提供。使用 Grip V2 的项目可参阅 [Grip V2 动作先验及原有训练路线](KEEPER.md)。

已训练高层的续训或回放需要单独提供对应的 `latest.pt`。原始高层检查点的 `identity` 记录低层三份权重、预测器及标定的摘要，续训须使用对应的原始文件。机载导出包的精简权重用于机载推理。参见 [机载接入](ONBOARD.md)。

实际仿真外参的参考值为 XYZ 平移约 `(0.230649, 0.000900, 0.083382)` 米，挂载旋转为 `(0, 0, 0)` 度，光学坐标到 BASELINK 的四元数按 xyzw 为 `(-0.5, 0.5, -0.5, 0.5)`。续训和回放时请使用原始配对 JSON 字节，以便通过摘要校验。

上游 URDF 文件的 SHA-256 为 `5f52126e4f6aa6eb67e3329b0bee8c2a645da3b96e98e3f59a574cc5e415f119`。下列 17 条路径相对于 `urdf/` 目录。

```text
../meshes/baselink.STL
../meshes/FL_FOOT_Link.STL
../meshes/FL_HIP_PITCH_Link.STL
../meshes/FL_HIP_ROLL_Link.STL
../meshes/FL_KNEE_Link.STL
../meshes/FR_FOOT_Link.STL
../meshes/FR_HIP_PITCH_Link.STL
../meshes/FR_HIP_ROLL_Link.STL
../meshes/FR_KNEE_Link.STL
../meshes/RL_FOOT_Link.STL
../meshes/RL_HIP_PITCH_Link.STL
../meshes/RL_HIP_ROLL_Link.STL
../meshes/RL_KNEE_Link.STL
../meshes/RR_FOOT_Link.STL
../meshes/RR_HIP_PITCH_Link.STL
../meshes/RR_HIP_ROLL_Link.STL
../meshes/RR_KNEE_Link.STL
```

## CPU 预检

```bash
py=.runtime/isaaclab-3.0-kit/bin/python
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src "$py" -B -m shoumen.ego_assets
"$py" scripts/server_preflight.py --assets-only
```

可用 `--low-level-dir`、`--predictor` 和 `--calibration` 覆盖预检的默认位置。第一条命令在 CPU 加载三个低层策略和预测器，核对标定配对并检查 URDF 与全部引用的网格。第二条命令进一步核对已验证上游提交的 URDF 和网格摘要。这两项检查均可在启动 Kit 之前完成。

## 生成新实验的资产

从获准的实验存档取得原始里程碑可用于续训。自己重新训练低层时，使用 `scripts/train_native.py` 生成包含三份权重与清单的里程碑。原低层记录使用 Newton、4096 并行环境、24 步 horizon、域随机化及 `video_v1`/`grip_v1`。命令形式和短训验收见 [服务器安装](../SERVER_REPRODUCTION.md#一轮短训与独立评估)。

新标定在 T1 回放的相机面板中按实际安装外参调整，使用 **Save mount** 写出 JSON 并留存原文件。原训练使用仿真外参和代码内的仿真深度内参。真机外参和深度内参应由实机标定取得。替换仿真标定时，先使用新文件重新采集并训练预测器，再开始新的 PPO 运行。

从同一标定重新生成预测器时，原 32×32 训练记录使用以下种子和规模。`1811` 供训练，`1812` 供 CNN 阈值选择，`9311`、`9312` 供独立评估。`train_depth_cnn.py` 默认在卷积前池化到 32×32。命令使用新输出目录，产生的权重须通过自己的留出评估。

```bash
py=.runtime/isaaclab-3.0-kit/bin/python
cal=private/ego/head_camera.json
data=runs/ego32-rebuild
for item in 1811:1024 1812:384 9311:512 9312:512; do
  seed=${item%:*}
  "$py" scripts/collect_ego_fusion.py --images --seed "$seed" \
    --num-envs "${item#*:}" --calibration "$cal" --output "$data/depth_$seed.pt"
done
"$py" scripts/train_depth_cnn.py --train "$data/depth_1811.pt" \
  --validation "$data/depth_1812.pt" --test "$data"/depth_{9311,9312}.pt \
  --seed 41 --batch 64 --steps 600 --out "$data/network"
"$py" scripts/encode_depth_cnn.py --detector "$data/network/detector.pt" \
  --sources "$data"/depth_{1811,1812,9311,9312}.pt --calibration "$cal" --out "$data/encoded"
"$py" scripts/fit_ego_fusion.py --train "$data/encoded/depth_1811.pt" \
  --test "$data"/encoded/depth_{9311,9312}.pt --seed 41 --steps 300 --batch 256 --out "$data/fit_41"
```

通过留出评估后，将 `fit_41/fused.pt` 放到新实验配置的预测器路径，并保存训练用标定及报告。已有 PPO 检查点继续使用其原始配对资产。
