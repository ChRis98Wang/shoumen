# T1 自身坐标 Planner 接入

本模块只输出一次高层请求。接入时先记录输出，不连接电机。机载端只需要 Python、PyTorch 和 NumPy，已用 Python 3.12 的 CPU 验证。仓库运行时设置 `PYTHONPATH="$PWD/src"`，不需要启动 Isaac Lab、Newton、ROS 或加载 URDF。推理包解压后，在含 `latest.pt` 的目录执行 `sha256sum -c SHA256SUMS`。将该目录加入控制进程的 Python 模块搜索路径。打包的 `latest.pt` 仅含高层 Actor 与接口元数据，不能用它续训。配套 `predictor.pt` 只保留推理用的 CNN、GRU、阈值和接口参数。导出前校验原始配对，`source_predictor_sha256` 记录源预测器摘要，`predictor_sha256` 校验交付的预测器。整包不含优化器、低层权重、动作先验和训练样本。

在源码目录内可以用 `python scripts/pack_onboard.py --checkpoint <相对系V4运行目录>/latest.pt --output <新文件>.zip` 重新导出，每次导出只取同目录且摘要匹配的预测器。

## 选择相机和 Planner 时序

打包、离线评估及使用推理包时，导入 `shoumen` 前设置同一个环境变量，例如 `export SHOUMEN_EGO_TIMING=fast10`。未设置时采用 `standard`。使用与决策频率和准备时间匹配的 Planner。程序还会核对预测器指纹、相机频率和预测时距。

| SHOUMEN_EGO_TIMING | 曝光频率 / 决策频率 | 两次决策间隔 | 提交至动作相位零点 | 跳跃、侧移、侧扑预测时距 |
|---|---|---|---|---|
| standard | 10 Hz / 10 Hz | 5 个控制窗 | 10 窗，200 ms | 440、460、500 ms |
| fast10 | 10 Hz / 10 Hz | 5 个控制窗 | 5 窗，100 ms | 340、360、400 ms |
| fast | 25 Hz / 25 Hz | 2 个控制窗 | 5 窗，100 ms | 340、360、400 ms |
| reactive | 10 Hz / 50 Hz | 1 个控制窗 | 5 窗，100 ms | 340、360、400 ms |

`reactive` 与 `fast10` 共用同一份冻结的 10 Hz CNN 和 GRU。两者的 Planner 分别按 50 Hz 和 10 Hz 训练与评估。对比两者可单独测量决策频率的影响。`fast` 需要每秒 25 张独立曝光。三种短准备配置均使用原有低层动作，前脚在实机上能否及时到达还需逐项验证。

`reactive` 每张新深度图只处理一次。每次送达有可用双帧的新窗口时，GRU 更新预测修正量。随后每个 20 ms 控制窗根据当前曝光年龄重新计算滚动减速或飞行重力项，复用上次修正量，并更新本体历史和时效门控。例如首次曝光为 0 ms、第二次为 100 ms、两帧延迟均为 105 ms 时，满足其他门控条件的最早提交时刻是 220 ms。若持续漏检，最新有效曝光超过 200 ms 后关闭提交。

## 信号约定

| 时刻 | 信号 | 坐标与单位 |
|---|---|---|
| 每次尝试开始 | `reset` 的 q、tilt | 站姿实测值，清空相机队列和动作锁。相位归零 |
| 每张图像送达 | 288×190 单通道 ToF | 已去畸变，数组形状 [190,288]，浮点米。径向量程用 radial=True，光轴深度用 False |
| 对应曝光时刻 | q、dq、tilt、gyro | 12 轴角度与速度、IMU 横滚和俯仰、机身系三轴角速度。单位 rad、rad/s |
| 每个 50 Hz 控制窗结束 | q、tilt、target | 窗末编码器、倾角及本窗已限位但未滤波的 12 个目标角，均为 rad |
| 每次决策 | 14 维输出 | 技能 ID、12 个归一化曲线系数、归一化闭合足距。无电机位置或力矩 |

所有时间戳使用同一单调时钟的秒数。若 IMU 和编码器以 200 Hz 采集，先在驱动侧保留带时间戳的本体历史，帧到达后回查曝光时刻。请勿使用送达时的姿态代替曝光时的姿态。50 Hz 本体历史单独采集，不能复制深度曝光时的本体数据当成后续控制窗的实测值。串行调用下面三个入口。控制时间取已完成控制窗的时间戳。相邻间隔若偏离一个 50 Hz 窗超过约半窗，模块会停止决策并报错，需待本次动作结束、恢复站姿后再 reset。每条 12 轴向量按 FL、FR、RL、RR 排列，每条腿依次为 HIP_ROLL、HIP_PITCH、KNEE，排除轮子。轴方向和零位采用 T1-V2 URDF 约定。

## 接到现有控制循环

`mount` 的平移是相机光心在 BASELINK 下的位置，单位米。四元数为光学坐标到 BASELINK 的单位旋转，顺序 xyzw。光学轴向右、下、前，机身轴向前、左、上。四个内参取实机矫正后的 288×190 网格，像素中心从 0 计数。模块将量程转成轴深并重采样到模型网格。仿真文件 `head_camera.json` 仅用于回放。安装位置、视场和深度噪声变化仍需真机复测。

```python
from shoumen.onboard import EgocentricPlanner
from shoumen.perception.head_camera import CameraMount

# 参数由设备标定和传感器驱动提供
planner = EgocentricPlanner(
    "latest.pt", mount=CameraMount(translation_m, optical_to_base_xyzw),
    intrinsics=(fx, fy, cx, cy), radial=reports_range, device="cpu",
)
planner.reset(t0, q=q0, tilt=roll_pitch0)

# 每次送达新帧，使用与曝光对齐的本体数据
planner.push_depth(t_exposure, t_received, depth_m=depth_m, q=q_exp,
                   tilt=roll_pitch_exp, dq=dq_exp, gyro=gyro_body_exp)

# 每个已完成的 50 Hz 窗调用一次，包括没有图像的窗
action = planner.control(t_control, q=q_now, tilt=roll_pitch_now, target=target_rad)
if action is not None:
    print(action.tolist())  # 只记录请求，观测可读 planner.last_observation
```

机载入口只接受使用 50 Hz 底层控制且相互配对的 V4 `latest.pt` 和 `predictor.pt`。四次曝光构成 [1,4,52]，CNN 和 GRU 冻结。球位相对曝光时双前脚 FK 中点，IMU 对齐重力，水平朝向随机身。相对球位预测按跳跃、侧移、侧扑排列。标准配置对应提交后的第 22、23、25 个控制窗，三种短准备配置对应第 17、18、20 个控制窗，均已计入准备时间。前两次有效观测必须来自不同曝光。还要求最近有效观测不超过 200 ms、间隔不超过 301 ms、来球速度方向及幅值通过检查。重复帧、复位前旧帧和过期帧会被丢弃。已知某次曝光丢图且仍有同步本体时，传入 `depth_m=None`，会保留该次本体并将视觉置为无效。若驱动无法提供丢失曝光的时间戳，则跳过该帧，按真实时间衰减。这种情况下历史槽与训练时模拟的已知漏帧有差异。不能给旧图重打时间戳。

205 维输入中，六组视觉值各含三维数值与有效位，分别配对六条 50 Hz 本体和指令记录。每条包含 q12、roll/pitch/0、target12。末尾为上次技能 one-hot 4、曲线 12、相位、指令足距和 FK 足距。训练时 Actor、Critic 和超时估值共用此布局。预测有效且仍站立才允许提交。机载端只运行 Actor。

`None` 表示本窗无需决策。技能 0 表示没有新请求，1、2、3 分别为侧移、侧扑、跳跃。首次非零技能后锁定，后续的 0 不撤销已有动作。足距换算为 `0.20 + 0.05 * (action[13] + 1)` 米。低层负责曲线解码和跟踪。一次尝试完成且恢复站姿后再显式 reset，不能用仿真门线、真球位或接触信号解锁。

## 离线验证范围

仓库的 `tests/check_onboard.py` 只读取已记录的深度、是否收到、延迟和同步本体，不向网络传入光学真值或预测标签。可选 `--encoded` 在原始曝光频率下离线核查四槽时序、有效位与预测数值。`reactive` 使用 `fast10` 的原始及编码记录，每两次曝光之间仍执行 5 个决策窗。记录缺少 50 Hz 控制命令，因此仅在该测试里保持最近的本体值并用站姿目标补齐。结果只验证高层接口和门控。机载应用仍需核对实际安装标定、时钟、前脚 FK、控制器关节顺序和低层解码。低层的历史姿态与曲线锚点仍有独立的坐标约定。

## 50-recovery 的低层接口

机载包只输出高层请求。下游低层只读取已提交的指令与本体测量。提交后立即传入完整曲线和负相位，按上表执行 10 或 5 个准备步，再执行 25 个动作步。恢复开始后前 25 步保持全幅，随后 50 步按新版平滑曲线收至 10%，第 50 个恢复步仍有 68.32% 调节幅度。用配套代码重新导出权重并核对回放。缩放只作用于相对站姿的偏移，回填的关节目标为缩放、限位后且低通前的值。详细时序和公式见 [Keeper 控制约定](KEEPER.md)。高层相位仍在 0 到 1 之间。更换低层后，应重新训练并评估配套 Planner。

### 三技能导出与离线回放

在装有仿真环境的工作站执行以下命令。使用同一份 50 Hz 先验、T1-V2 资产和当前分支训练的三技能快照。导出检查关节顺序、限位、权重指纹和 Actor 数值，文件只包含三个 CPU Actor 的参数和接口信息。输出路径必须为新文件。

```bash
CKPT=runs/50-recovery-realign/milestones/update_0023000
python scripts/export_keeper.py --checkpoint-dir "$CKPT" --output keeper-3750.pt
python scripts/check_keeper_replay.py --checkpoint-dir "$CKPT" --exported keeper-3750.pt
```

第二条脚本使用 CPU Newton 和本地已转换的 USD 缓存，逐窗核对收到的 438 维观测、限位后目标、滤波后目标和每个控制窗最后一次 PD 更新收到的目标。默认按 `deploy-wide` 模拟指令传输，可指定 `--dr-preset deploy` 对照旧版。无参数时只用随机 Actor 检查接口。每条环境在首次终止后停止对照，需同时查看窗口数与失败代码。提前失败不能算作运动成功。

在离线记录机上使用本版本的 `src`、PyTorch 和 NumPy 即可，加载不需要动作先验或 Isaac Lab。配套高层推理包也包含回放模块，低层权重需独立导出。与 Planner 联用时核对其 `identity["low_level_sha256"]`。

```python
from shoumen.onboard import load_planner_replay

shadow = load_planner_replay("keeper-3750.pt", low_level_sha256=planner_identity["low_level_sha256"])
shadow.reset(t0, q=q0, rpy=rpy0)
for stamp, q, rpy, request in recorded_windows:
    result = shadow.control(stamp, q=q, rpy=rpy, request=request)
    log(stamp, result.target, result.filtered)
```

与高层联调时使用上面的 `load_planner_replay`，它按当前配置进入负相位。单独验证原始低层的 `shoumen.keeper_export.load_replay` 仍固定准备 10 步。独立回放可省略 `low_level_sha256` 参数。首个窗在复位后 20 ms，后续每 20 ms 输入一次收到的编码器和 IMU 横滚、俯仰、航向，单位为弧度。用复位时测得的航向作零点，双前足间距由同窗编码器正运动学计算。请求为当前已提交的 14 维输出或 None，首次非零技能锁定，曲线输入为相对 P0 的偏移。掉帧或无效读数会中断回放，需重新初始化。不得把仿真正运动学真值、接触或球真值作为补帧数据。

该接口只记录关节目标。50 Hz 输出不含电机端的 PD 控制。仿真每 2 ms 重新计算一次腿部力矩。若实际内环为 200 Hz，应先按实测周期、传输延迟、限幅和增益重做仿真与回放。先核对关节符号、零位、时间戳、饱和和丢帧，再进行独立的硬件验证。
