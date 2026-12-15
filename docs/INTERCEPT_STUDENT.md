# Intercept V2 传感器学生

先独立测量 Teacher 的拦截效果。下列实验需要已训练的 Teacher、冻结的相对球位 GRU 及其相机标定、Teacher 使用的三份 Grip V2 策略。如训练 Teacher 时带了低层残差，向训练和评估命令都传入相同的 `--residual` 检查点。路径在仓库根目录解析。

```bash
py=.runtime/isaaclab-3.0-kit/bin/python
sensor=(--predictor runs/planner/ego32_tracker_2048_20261213/predictor.pt
        --calibration runs/calibration/head_camera.json
        --low-level-dir runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910)
"$py" -u scripts/distill_intercept.py "${sensor[@]}" \
  --teacher runs/planner/intercept_v2/latest.pt \
  --out-dir runs/planner/intercept_student --updates 500
"$py" -u scripts/distill_intercept.py "${sensor[@]}" \
  --evaluate-student runs/planner/intercept_student/student.pt \
  --out-dir runs/eval/intercept_student --seed 482901 --num-envs 200
```

两次运行各使用新的输出目录。示例中的 GRU 是 SW 本地路径，可替换为自己训练的兼容版本。默认在 CUDA 上训练，256 个环境、每批 32 次高层决策、种子 1044。CPU 短测使用 `--device cpu --num-envs 6 --updates 1 --rollout-steps 10`，并准备好 `.cache/isaaclab-newton-kit-t1-usd` 或传入 `--usd-cache`。

## 采样和更新

- 每个 10 Hz 决策时刻配对两种输入。学生只接收 205 维相对观测，包含冻结感知头的预测、编码器、IMU 和本地指令历史。教师在独立支路中使用 214 维仿真观测，包含每秒 30 次采样的球位真值、速度和足端位置。每次重置只清该环境的历史。
- 所有机器人动作由学生采样。预测未就绪或动作已锁定时只能等待。首次提交包括技能、12 个曲线参数、足距和额外 0 到 2 个控制窗的启动延迟。每球最多提交一次。
- 教师冻结。仅在学生可决策且仿真有效时，最小化教师到学生的联合 KL。技能 KL 加上三个非等待技能各自的延迟 KL 与连续指令 KL，按教师选择该技能的概率加权。连续指令共享 tanh 映射，在变换前的高斯空间计算 KL。Adam 学习率为 0.0003，梯度范数上限为 0.5，每批有样本才更新一次。
- `metrics.jsonl` 的 `decisions` 表示该批有效决策数，`updates` 为实际更新数。首个有效更新、每 25 次更新和结束时写入 `student.pt`。其中只有学生动作网络参数和来源元数据，无 Teacher 权重、优化器、Critic 或仿真状态。该检查点用于仿真评估，未接入原有 14 维机载控制端。

独立评估完全移除教师观测和教师网络，核验感知、标定、三技能和可选残差的指纹。结果保存在 `report.json` 和 `shots.csv`。使用与 Teacher 相同的留出种子及发球数，核对空门射正分母。低蒸馏损失本身不能证明扑救效果。
