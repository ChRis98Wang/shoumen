# Linux 服务器安装与最短验证

需要 Linux x86-64、可运行 Isaac Sim 6.2 的 NVIDIA RTX GPU 和兼容驱动、`uv`、Python 3.12。正式训练使用 Isaac Lab 3.0.0、Newton 1.6.1、Warp 1.17.0、RSL-RL 5.5.1、PyTorch 2.11 和 CUDA 13.0。Kit 首次使用前须阅读并接受相关条款。只从获准来源取得 T1-V2 URDF 和配套网格，保留相对路径。

```bash
git clone --branch 50 https://github.com/ChRis98Wang/shoumen.git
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
"$KIT_PY" scripts/server_preflight.py --assets-only
```

请按 [Keeper 动作先验](docs/KEEPER.md) 准备 50 Hz 参考表，随后在同一终端执行以下检查。

```bash
bash scripts/train_50hz.sh --check
"$KIT_PY" scripts/server_preflight.py --device cuda:0 --smoke
"$KIT_PY" -m pytest -q tests/test_tracker_dr.py tests/test_gpu_task.py tests/test_grip_v2.py
```

## 一轮短训与独立评估

```bash
OUT="runs/smoke-$(date +%Y%m%d-%H%M%S)"
"$KIT_PY" -u scripts/train_native.py --physics newton --headless --device cuda:0 \
  --skill all --num-envs 96 --horizon 40 --skill-seeds 41 42 43 --randomize \
  --imitation-mode keeper_v1 --reward-profile 50hz --from-scratch \
  --total-updates 1 --milestone-every 1 --urdf "$SHOUMEN_T1_URDF" --output "$OUT"
"$KIT_PY" scripts/eval.py --checkpoint-dir "$OUT/milestones/update_0000001" \
  --urdf "$SHOUMEN_T1_URDF" --num-envs 6 --trials-per-side 1 \
  --seed 482901 --out-dir "$OUT/eval"
"$KIT_PY" scripts/play.py --help
"$KIT_PY" scripts/planner.py --help
```

一轮短训仅验证运行链路。正式训练命令见 [README.md](README.md)。续训要保留三个技能权重与同一份 `manifest.json`，并用同样的解释器、资产和匹配的训练配置。
