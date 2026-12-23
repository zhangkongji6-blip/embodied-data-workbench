# Unitree G1 数据集盘点与质检记录（2026-12-23）

## 数据范围

本次盘点覆盖本机两份 G1 遥操作数据（原始数据不进入 Git）：

| 数据根目录 | 说明 |
| --- | --- |
| `~/wbc_pico_record/data/tasks` | 任务化采集，带 `labels.json`；机器人动作目标 `robot_q_desired` / `hand_cmd` |
| `~/wbc_pico_new/data` | 早期 Pico 遥操作采集，无 `labels.json`；动作侧为 82 维 `actions.frame` + `hand_cmd` |

复现命令：

```bash
python3 -m embodied_audit index ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_index
python3 -m embodied_audit index ~/wbc_pico_new/data \
  --config configs/g1.yaml --out runs/g1_new_index
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_pilot --limit 20 --select smallest
python3 -m embodied_audit audit ~/wbc_pico_new/data \
  --config configs/g1.yaml --out runs/g1_audit_new_pilot --limit 4 --select smallest
```

## 全量元数据盘点

| 数据集 | 文件 | 可读 | 损坏 | 大小 (GB) | 帧数 | 时长 (h) |
| --- | --- | --- | --- | --- | --- | --- |
| `wbc_pico_record/data/tasks` | 445 | 441 | 4 | 182.53 | 834,131 | 8.84 |
| `wbc_pico_new/data` | 27 | 26 | 1 | 9.31 | 83,289 | 0.77 |
| **合计** | **472** | **467** | **5** | **191.84** | **917,420** | **9.61** |

### 任务与机型构成

`wbc_pico_record/data/tasks` 任务分布：

| 任务 | 文件数 | 可读 | 损坏 | 总帧数 | 中位 fps |
| --- | --- | --- | --- | --- | --- |
| make_the_bed | 164 | 164 | 0 | 126,641 | 26.87 |
| organize_bedroom | 13 | 13 | 0 | 65,307 | 26.12 |
| pick_drink_and_snack_from_store_721 | 116 | 114 | 2 | 432,142 | 26.15 |
| prepare_breakfast | 112 | 110 | 2 | 120,578 | 26.79 |
| shop_for_daily_items | 35 | 35 | 0 | 87,297 | 27.87 |
| walk_to_table_put_cups_and_rack_plates_in_dishwasher | 5 | 5 | 0 | 2,166 | 25.55 |

`wbc_pico_new/data` 任务分布：`default_task` 3 个文件（1,820 帧），
`make_the_washbasin_inspire` 24 个文件（81,469 帧）；可读 26 个、损坏 1 个。

机型 / 灵巧手组合（可读 episode 数）：`11944 brainco` 150、`8525 brainco` 124、
`10266 inspire` 96、`8720 brainco` 47、`10266 brainco` 19、`7297 inspire` 5、
`8730 inspire`（`wbc_pico_new`）26。`wbc_pico_record` 的帧率中位数为 26.67 fps
（最小 4.19、最大 29.86），`wbc_pico_new` 为 29.90 fps（最小 28.92、最大 29.98）。

![按任务统计](assets/episodes_by_task.png)

![按机器人统计](assets/episodes_by_robot.png)

## 数据治理异常

### 损坏的 MCAP（5 个，约 3.5 GB）

| 文件 | 大小 (GB) | 问题 |
| --- | --- | --- |
| `wbc_pico_record/.../pick_drink_and_snack_from_store_721/2026_06_23_robot_8525/episode_0007.mcap` | 1.16 | record opcode/length 非法 |
| `wbc_pico_record/.../pick_drink_and_snack_from_store_721/2026_06_25_robot_8525/episode_0008.mcap` | 1.16 | record opcode/length 非法 |
| `wbc_pico_record/.../prepare_breakfast/2026_06_12_robot_10266/episode_0045.mcap` | 0.55 | record opcode/length 非法 |
| `wbc_pico_record/.../prepare_breakfast/2026_06_12_robot_10266/episode_0059.mcap` | 0.35 | record opcode/length 非法 |
| `wbc_pico_new/.../make_the_washbasin_inspire/2026_06_03/episode_0009.mcap` | 0.31 | record opcode/length 非法 |

### 标签文件（labels.json）一致性问题

- `wbc_pico_record` 的 445 个 MCAP 中只有 **249** 个带标签状态，且全部为 `unreviewed`；**196** 个没有标签
- `make_the_bed/labels.json`：166 条标签，但磁盘 164 个 mcap；152 条标签无对应 mcap，150 个 mcap 无标签
- `prepare_breakfast`：118 条标签 vs 112 个 mcap；47 条标签无对应 mcap，41 个 mcap 无标签
- `shop_for_daily_items`：66 条标签 vs 35 个 mcap；31 条标签无对应 mcap
- `organize_shoe_rack/labels.json` 有 3 条记录（normal 2 / good 1），但磁盘上 **0 个 mcap**
- `organize_bedroom`：15 条标签 vs 13 个 mcap；5 条标签无对应 mcap，3 个 mcap 无标签
- `wbc_pico_new` 没有任何 `labels.json`

### 两代采集 schema 差异

`wbc_pico_record` 的 `/whole_body/frame`：`states = {robot_q_current: 36, hand_state: 12, ee_state: 12}`，
`actions = {robot_q_desired: 36, hand_cmd: 12, ee_state: 12}`，可以做三组状态-动作跟踪误差。

`wbc_pico_new` 的 `/whole_body/frame`：`states = {robot_q_current: 36, hand_state: 12}`，
`actions = {frame: 82, hand_cmd: 12}`（82 维原始 Pico 姿态动作，不是机器人关节目标）。
因此该数据集只能计算 `hand_state -> hand_cmd` 跟踪误差，不能计算机器人关节跟踪 MAE；
工具链已按字段存在性自动跳过不存在的跟踪对。

## 帧级质检试检（按机型/相机标定）

标定样本共 **30 个 episode**，覆盖全部 7 种机器人/灵巧手组合：
`wbc_pico_record` 20 个最小 episode + 按机型补充的 6 个 + `wbc_pico_new` 4 个最小 episode。

### 标定后的试检结果

- 20 个 `wbc_pico_record` 最小 episode：**good 6 / warn 14 / bad 0**；
  flags：`joint_speed:robot_q_current=12`、`timestamp_gap=5`、`low_fps=1`、
  `blur:color_0=1`、`blur:color_2=1`、四路相机冻结各 1
- 4 个 `wbc_pico_new` 最小 episode：**good 0 / warn 4 / bad 0**；
  四路相机均出现重复帧（冻结）告警，部分 episode 的 `robot_q_current` 速度超过 8 rad/s
- 30 个标定样本合计：**good 7 / warn 23 / bad 0**；
  flags：`joint_speed:robot_q_current=20`、`joint_speed:hand_state=1`、
  `frozen:color_0/1/2=5`、`frozen:color_3=7`、`timestamp_gap=5`、`low_fps=1`、
  `blur:color_0=1`、`blur:color_2=2`
- 跟踪误差中位 MAE（20 个 `wbc_pico_record` 试检样本）：
  `robot_q_current->robot_q_desired` 0.0334、`hand_state->hand_cmd` 0.0275、
  `ee_state->ee_state` 0.0585（阈值 0.25）

### 典型异常案例

- `organize_bedroom/2026_06_11_robot_8525/episode_0003`：四路相机全部冻结，且存在约 2.6 s 时间戳断层
- `prepare_breakfast/2026_06_12_robot_10266/episode_0069`：仅 4.16 fps，存在约 27.8 s 时间戳空洞
- `make_the_washbasin_inspire/2026_06_03/episode_0005`：四路相机在 309 帧中有 295 帧重复（疑似相机冻结）
- `make_the_washbasin_inspire/2026_06_03/episode_0008`：`color_2` 在 689 帧中有 684 帧重复
- `robot_q_current` 瞬时速度超 8 rad/s 的 episode 较多（20/30），作为 warn 复核项；
  需要更大规模的分布标定后才能区分真实快速动作与异常跳变

### 逐机器人相机清晰度阈值

按 `threshold = max(5, 0.3 * median(episode blur p05))` 在标定样本上自动计算：

| 机器人 / 灵巧手 | color_0 | color_1 | color_2 | color_3 | 标定 episode 数 |
| --- | --- | --- | --- | --- | --- |
| 10266 brainco | 136.4 | 120.2 | 21.4 | 35.0 | 2 |
| 10266 inspire | 130.3 | 109.4 | 38.8 | 56.3 | 9 |
| 11944 brainco | 43.3 | 42.4 | 15.9 | 42.4 | 5 |
| 7297 inspire | 46.7 | 44.4 | 44.7 | 40.6 | 4 |
| 8525 brainco | 60.7 | 106.3 | 126.8 | 9.4 | 2 |
| 8720 brainco | 76.6 | 73.5 | 25.2 | 61.7 | 4 |
| 8730 inspire | 156.8 | 150.6 | 36.2 | 39.5 | 4 |

未出现在表中的机器人会回退到 `configs/g1.yaml` 的全局 `camera_blur_thresholds`。
这些阈值基于每个机型 2–9 个 episode 的小样本，属于初始标定，不代表全量最优值。

## 扩大采样质检（`--frame-stride 5`，每 5 帧取 1 帧）

为了验证更大范围扫描的能力，对 `wbc_pico_record` 最小的 50 个 episode 以及
`wbc_pico_new` 全部 27 个 episode 做了步长 5 的质检：

| 范围 | episode | good | warn | bad | 耗时 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `wbc_pico_record` 最小 50 个 | 50 | 41 | 9 | 0 | ~1.5 分钟 | flags：`blur:color_0=7`、`blur:color_2=1`、四路 frozen 各 1、`low_fps=1` |
| `wbc_pico_new` 全部 | 27 | 21 | 5 | 1 | ~3.9 分钟 | 1 个损坏文件记为 `load_error`；`frozen:color_2=4`、其余三路各 2、`joint_speed:robot_q_current=1` |

- 50 个 record episode 的跟踪误差中位 MAE：`robot_q_current->robot_q_desired` 0.0352、
  `hand_state->hand_cmd` 0.0489、`ee_state->ee_state` 0.0602
- `wbc_pico_new` 全部 26 个可读 episode 的 `hand_state->hand_cmd` 中位 MAE 为 0.0230
- 注意：步长采样会跳过中间帧，时间戳断层判定会被禁用，瞬时关节速度峰值也会被平滑；
  因此步长结果用于快速普查，不替代逐帧质检

![50 episode 步长质检总览](assets/audit_overview_50ep.png)

![wbc_pico_new 全部 episode 步长质检总览](assets/audit_overview_new_all.png)

![质检总览](assets/audit_overview.png)

![状态动作跟踪误差](assets/tracking_error.png)

## 结论与后续

1. 全量索引可在一分钟内定位损坏文件、帧率异常和标签/磁盘不一致（5 个损坏 MCAP、大量陈旧标签）。
2. 30 个样本的帧级质检耗时约 5 分钟，发现相机冻结、时间戳断层、低帧率、动作跳变等复核项；
   其中 `warn` 占多数，说明当前阈值偏保守，适合作为人工复核队列而不是直接丢弃。
3. 已加入 `--frame-stride` 帧采样并验证了 50 个 record episode + 全部 27 个 new episode 的扫描；
   全量 445 个 record episode 仍需要更快的读取/解码策略，同时把 `labels.json`
   的人工复筛状态与自动质检结论合并成统一验收台账。
4. 原始数据与图像不进入 Git；本仓库仅提交代码、聚合统计和图表。
