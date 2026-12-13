# Agent 接手指南

从 [环境部署](SERVER_REPRODUCTION.md) 开始，先做预检和短训，不直接提交长跑。Toy 和 Shoumen 是独立项目。

- 低层：`scripts/train_native.py`；奖励入口 `src/shoumen/learning/`；域随机化 `src/shoumen/sim/tracker_dr.py`。
- 高层：`scripts/planner.py` 与 `src/shoumen/planner_run.py`。先冻结低层再比较高层。
- 做奖励 A/B 时，固定父权重、seed、场景、样本预算、DR 和验收口径。一次只改一组奖励。
- 低层按技能和方向汇报动作是否达标、末秒稳定、朝向及稳定与朝向交集。高层分开统计进球、触球、持球。比较回退案例时对齐触地时刻、对应关节和有明确来源的 IMU 通道；缺数据就标缺失。
- 公司机器按其规则只拉取、不推送。所有原始日志、校准和模型保存在获准位置。
