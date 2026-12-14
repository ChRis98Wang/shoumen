# EVAL_CARD

评估卡读取已完成的本地评估结果。默认在当前目录新建 `EVAL_CARD.md`。用 `--output` 指定其他新文件。源文件无效或评估无法配对时，命令写出脱敏诊断卡并返回非零退出码。正常单侧诊断和入口检查返回零。原始数据、控制器和关节时序留在本地。卡片使用固定标签、协议摘要、计数及测量值，可供人工核对后转交。

## Shoumen

```bash
python3 scripts/eval_card.py shoumen run-a run-b \
  --holdout-seed 482901 --output shoumen-card.md
```

每侧可给评估目录或 `episodes.csv`。脚本默认读取 CSV 同目录的 `config.json`，也可用 `--config-a` 和 `--config-b` 指定。两侧须覆盖相同的技能、方向、批次种子和试次。脚本核对每个试次的 lane、准备步、延迟、足距、接触、外力和增益输入，以及配置中的批次预算、随机化和评分设置。各方向独立计算，提前结束的回合仍计入分母。

侧移、侧扑、跳跃各分左、右。主指标使用官方 `stable_facing_last_second`，要求末秒每帧站稳且朝向误差不超过 30°。表内同时给出动作通过、单独站稳和综合通过。旧 CSV 缺少朝向主指标时按未采集显示，已有辅助指标保留为诊断。

### 多个留出种子

```bash
python3 scripts/eval_card.py shoumen run-a1 run-b1 \
  --pair run-a2 run-b2 \
  --holdout-seed 482901 --holdout-seed 482902 \
  --output shoumen-holdout-card.md
```

每个 `--pair` 增加一组完整的 A/B 评估。追加组的配置取自各自 CSV 同目录的 `config.json`，`--config-a` / `--config-b` 用于首对。各组保持相同的场景、随机化与评分协议，A/B 各自使用同一权重。卡片按种子升序为留出组编号，并列出各组六方向主指标。总表先累加各组的回合数及通过数，再计算比例。一个留出组内的 A/B 回合预算须相同，各组可使用不同的配对预算。

配对评估核对每组评估输入和回合预算。卡片另列训练记录中的样本预算状态，训练奖励归因需要独立的训练对照。

多组模式从每侧评估目录查找关节诊断。显式 `--telemetry-a` / `--telemetry-b` 用于首对，其他配对按自己的评估目录解析。卡片分组列出遥测覆盖。关节表合并所有留出组中双侧都采集的有效帧，再计算跟踪 RMS 和前三名。典型案例使用所属组的遥测。

## Toy

```bash
python3 scripts/eval_card.py toy eval.jsonl \
  --controller-a 0 --controller-b 1 \
  --holdout-seed 101 --holdout-seed 102 --holdout-seed 103 \
  --output toy-card.md
```

可读取单份含两组控制器的 JSONL，或两份 JSONL。每个布局内两侧都要有相位 0 和 0.5，且必须为同一批布局。当前格式优先按 `checkpoint_index` 选择，旧记录可用本地控制器标签。同一文件恰有两个权重时可省略选择参数，有序号时按序号，旧标签按字典序。普通控制器、净空辅助和显式落足目标可用本地标签选择。输出使用 A/B 及固定的控制模式名称。

主指标为无碰撞到达。碰撞定义为单个物理接触力超过 0.5 N。卡片还列出摔倒、超时和越界，明确使用显式落足目标的组才单列 `target_blocked`。首碰按机器人部位汇总，物理子步前向距离和旧日志的终止步前向位置分列。缺少首碰部位时标为未采集。

旧格式可用 `--toy-protocol` 提供本地 JSON 补录已核实的字段。脚本会标出使用的补录字段，并核对所有已有证据。

```json
{
  "toys": 16,
  "limit_n": 0.5,
  "max_steps": 900,
  "explicit_targets_a": false,
  "explicit_targets_b": true
}
```

也可使用 `controller_mode_a` / `controller_mode_b`（`reference`、`policy`、`clearance`、`placement` 或 `both`）。`phases_a` / `phases_b` 是按输入中各自所选回合顺序给出的起步相位数组，只在操作者掌握每个记录的实际相位时填写。无相位证据时无法配对。预设时限可从官方 `max_steps` 字段、同一评估的超时回合或已核实的协议读取。关闭域随机化时，官方 JSONL 省略 `domain`。开启时脚本检查每对回合的域和布局记录。

## 留出与遥测

每个固定留出种子用一个 `--holdout-seed` 指定。只有完整配对且协议可核实时，明确声明的留出结果才标为固定留出配对评估。入口短测加 `--smoke`，卡片标为仅诊断。单侧输入、无法确认的评估设置和缺少主指标的日志同样用于诊断。主指标的结论依据逐回合结果和分母。

有翻转时各选一对明显改善和明显退步。先选双方都有时序和接触事件的配对，再选双方都有时序的配对，其余回合按指标变化排序。Shoumen 依次比较站稳、动作、综合通过、回合末连续站稳步数和末帧朝向误差。Toy 比较无碰撞到达翻转后的前向位置变化。局部行号、批次、种子、路径等定位信息仅作为 Python 接口的本地结果保留。

单组模式自动查找评估文件旁的诊断文件。Toy 还检查同目录下的 `traces/`。位置不唯一时用 `--telemetry-a` / `--telemetry-b` 显式选择。Shoumen 支持本地评估目录内的 `batch_*.diagnostics.npz` 或单个该文件。Toy 支持评估保存的每回合 NPZ 或含这些文件的目录。完整配对显示采集覆盖，典型回合显示一次落地或首碰玩具附近的关节与惯性对齐。来源、坐标系或接触事件无法核实的通道标明缺失。

`scripts.eval_card.build_eval_card(...)` 返回 `EvalCard`。用 `additional_pairs=((a2, b2), ...)` 追加留出组。`markdown` 是脱敏卡片，`examples` 和 `telemetry` 用于本地诊断。`telemetry_alignment` 保存本地时序汇总，多组模式按留出组顺序返回。`paired` 和 `decision_ready` 分别表示配对和固定留出评估状态，`input_error` 表示读入失败、格式无效或配对冲突。
