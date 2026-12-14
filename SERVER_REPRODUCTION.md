# Linux 服务器安装与最短验证

需要 Linux x86-64、可运行 Isaac Sim 6.2 的 NVIDIA RTX GPU 和兼容驱动、`uv`、Python 3.12。正式训练使用 Isaac Lab 3.0.0、Newton 1.6.1、Warp 1.17.0、RSL-RL 5.5.1、PyTorch 2.11 和 CUDA 13.0。Kit 首次使用前须阅读并接受相关条款。只从获准来源取得 T1-V2 URDF 和配套网格，保留相对路径。

```bash
git clone --branch feat/manager-based https://github.com/ChRis98Wang/shoumen.git
cd shoumen
uv python install 3.12.13
uv venv --python 3.12.13 .runtime/isaaclab-3.0-kit
KIT_PY="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
curl -fLsS https://raw.githubusercontent.com/isaac-sim/IsaacLab/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4/tools/wheel_builder/uv-overrides.txt \
  -o .runtime/isaaclab-3.0-uv-overrides.txt
uv pip install --python "$KIT_PY" --overrides .runtime/isaaclab-3.0-uv-overrides.txt \
  --index https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease allow \
  --torch-backend cu130 'isaaclab[isaacsim]==3.0.0' tensorboard pytest
uv pip install --python "$KIT_PY" --no-deps -e .
export SHOUMEN_ISAACSIM_PYTHON="$KIT_PY"
export SHOUMEN_T1_URDF=/path/to/T1-V2.urdf
nvidia-smi
"$KIT_PY" scripts/list_envs.py --keyword Shoumen
"$KIT_PY" scripts/server_preflight.py --assets-only
"$KIT_PY" scripts/server_preflight.py --device cuda:0 --smoke
"$KIT_PY" -m pytest -q tests/test_tracker_dr.py tests/test_gpu_task.py tests/test_grip_v2.py
```

## 一轮短训与独立评估

```bash
OUT="runs/smoke-$(date +%Y%m%d-%H%M%S)"
"$KIT_PY" -u scripts/train_native.py --physics newton --headless --device cuda:0 \
  --skill all --num-envs 6 --horizon 8 --skill-seeds 41 42 43 --randomize \
  --imitation-mode video_v1 --reward-profile grip_v1 --from-scratch \
  --total-updates 1 --milestone-every 1 --urdf "$SHOUMEN_T1_URDF" --output "$OUT"
"$KIT_PY" scripts/eval.py --checkpoint-dir "$OUT/milestones/update_0000001" \
  --urdf "$SHOUMEN_T1_URDF" --num-envs 6 --trials-per-side 1 \
  --seed 482901 --out-dir "$OUT/eval" --diagnostic-trials-per-side 1
"$KIT_PY" scripts/eval_card.py shoumen "$OUT/eval" --smoke --output "$OUT/EVAL_CARD.md"
"$KIT_PY" scripts/play.py --help
"$KIT_PY" scripts/planner.py --help
```

一轮短训只验证运行链路，不代表策略表现。续训要保留三个技能权重与同一份 `manifest.json`，并用同样的解释器、资产和匹配的训练配置。


## 工作区与验收

[Manager 任务和张量路径](docs/MANAGER.md)列出了任务入口、PPO 计分边界和独立检查命令。公司机器在获准的目录拉取分支，单独配置模型和权重。对照版本放在独立工作树，各自使用新的输出目录。复用 Kit 解释器时，将当前工作树的 `src` 放在 `PYTHONPATH` 最前面，不要覆盖其他训练依赖的安装。

正式比较用同一入口、固定留出种子和相同回合预算，按[评估卡说明](docs/EVAL_CARD.md)运行一次汇总。只复制生成的脱敏文本，原始轨迹、标定、资产、权重和运行日志留在本地。
