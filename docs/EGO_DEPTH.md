# 深度 Planner

在 50 Hz Keeper 上训练 Dot 的 10 Hz 自视角 Planner，请看[服务器启动和配对评估](EGO_PLANNER.md)。

在同一套仿真设置中先验证并冻结低层，再通过 `scripts/planner.py --help` 检查高层训练和评估所需参数。深度标定使用当前传感器配置；标定文件和权重须从获准位置单独提供。评估分别记录进球、触球和持球。
