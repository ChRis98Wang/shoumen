# Shoumen

四足 T1 足球守门仿真。低层学习侧移、侧扑与跳跃，高层 Planner 选择技能并生成动作指令。

- [服务器环境、安装、短训、评估与回放](SERVER_REPRODUCTION.md)
- [Agent 接手说明](AGENTS.md)
- [第三方资产与许可](THIRD_PARTY.md)

本仓库提供源码、配置和测试，不包含机器人模型、训练权重或运行数据。机器人模型须另行准备。仓库开放并不意味着任何策略已达标或可用于真机。

- [三技能评估、域随机化对照和实验版本](experiments/README.md)

## 自身坐标 Planner 与 Grip V2

- [12/22 服务器训练、私有输入、热启动与配对评估](docs/EGO_PLANNER.md)
- [机载 ToF、IMU、编码器接入和推理包导出](docs/ONBOARD.md)
- [Grip V2 动作参考导入、校验和续训](docs/KEEPER.md)
