# Grip V2 动作先验

新建 `grip_v2` 训练默认使用 `keeper_v1`。已有训练目录按保存的模式和指纹续训。需要复现视频先验时显式指定 `--imitation-mode video_v1`。原始动作、训练参考表和模型都需在本机准备。

## 本地导入

在项目根目录，使用安装训练依赖的 Python。以下三种来源任选一种。

- 在根目录放置 `T1_Keeper_Motions.zip`，其中包含左右侧移、左右侧扑和一次跳跃的五个 200 Hz NPZ 片段。每段包含时间、关节名、关节角、机身位置及姿态，并提供拦截时间或同步球位和四足坐标。
- 如果有配套播放器，运行 `python scripts/import_keeper_player.py /path/to/T1_Keeper_Player.html`。转换器仅读取静态数据，验证 T1 关节顺序和采样时间，将结果写入 `incoming/keeper_v1.npz`。
- 从私有训练包恢复 `incoming/keeper_v1.npz`，并在有配套摘要时执行 `sha256sum -c incoming/keeper.sha256`。

运行 `PYTHONPATH=src python -m shoumen.learning.keeper_motion` 查看来源、参考指纹和拦截帧。缺少来源、原始包与姿态表指纹冲突、续训目录与参考不匹配时均会退出。仅在私有训练包需要携带参考时使用 `python scripts/pack_server.py --with-keeper --output dist/keeper-training.tar.gz`。

## 训练与部署边界

参考只用于训练和评分。15 步动作窗中，侧移、侧扑、跳跃分别在第 8、9、7 步对齐拦截时刻。重采样会改变动作速度，不可把参考表直接作为电机指令。高层只使用自身坐标下的传感器观测和控制历史，详见 [机载接入](ONBOARD.md)。
