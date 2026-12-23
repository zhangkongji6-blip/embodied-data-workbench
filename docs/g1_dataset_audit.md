# Unitree G1 数据集盘点与质检记录（2026-12-23）

## 数据范围

- 本地数据集：`~/wbc_pico_record/data/tasks`（Pico VR 遥操作 G1 采集）
- 不包含原始数据、图像内容；本仓库只记录代码、聚合统计和演示图表
- 运行方式：

```bash
python3 -m embodied_audit index ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_index
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_pilot --limit 20 --select smallest
```

## 全量元数据盘点（445 个 MCAP）

- 可读 **441** 个，损坏 **4** 个；总计 **182.53 GB**
- 有效帧 **834,131** 帧，总时长 **8.84 小时**
- 单 episode 帧数：最小 47，中位 946，最大 8,726
- 帧率：最小 4.19 fps，中位 26.67 fps，最大 29.86 fps（存在时间戳空洞/低帧率 episode）
- 任务分布：`make_the_bed` 164、`pick_drink_and_snack_from_store_721` 116、
  `prepare_breakfast` 112、`shop_for_daily_items` 35、`organize_bedroom` 13、
  `walk_to_table_put_cups_and_rack_plates_in_dishwasher` 5
- 机型/灵巧手：`10266 inspire` 96、`10266 brainco` 19、`11944 brainco` 150、
  `8525 brainco` 124、`8720 brainco` 47、`7297 inspire` 5

![按任务统计](assets/episodes_by_task.png)

![按机器人统计](assets/episodes_by_robot.png)

## 数据治理异常

### 损坏的 MCAP（4 个，共约 3.2 GB）

| 文件 | 大小 (GB) | 问题 |
| --- | --- | --- |
| pick_drink_and_snack_from_store_721/2026_06_23_robot_8525/episode_0007.mcap | 1.16 | record opcode/length 非法 |
| pick_drink_and_snack_from_store_721/2026_06_25_robot_8525/episode_0008.mcap | 1.16 | record opcode/length 非法 |
| prepare_breakfast/2026_06_12_robot_10266/episode_0045.mcap | 0.55 | record opcode/length 非法 |
| prepare_breakfast/2026_06_12_robot_10266/episode_0059.mcap | 0.35 | record opcode/length 非法 |

### 标签文件（labels.json）一致性问题

- 445 个 MCAP 中只有 **249** 个带标签状态，且全部为 `unreviewed`；**196** 个没有标签
- `make_the_bed/labels.json`：166 条标签，但磁盘 164 个 mcap；152 条标签无对应 mcap，150 个 mcap 无标签
- `prepare_breakfast`：118 条标签 vs 112 个 mcap；47 条标签无对应 mcap，41 个 mcap 无标签
- `shop_for_daily_items`：66 条标签 vs 35 个 mcap；31 条标签无对应 mcap
- `organize_shoe_rack/labels.json` 有 3 条记录（normal 2 / good 1），但磁盘上 **0 个 mcap**
- `organize_bedroom`：15 条标签 vs 13 个 mcap；5 条标签无对应 mcap，3 个 mcap 无标签

这些不一致说明标签/索引需要版本化或定期与磁盘对账，不能直接拿 labels.json 当数据清单。

## 小样本质量试检（20 个最小 episode）

按文件体积取最小的 20 个 episode 做完整帧级质检（不是全量随机样本）：

```text
Audited 20 episodes: good 6, warn 14, bad 0
Flags: blur:color_0=1, blur:color_2=2, frozen:color_0..3=1 each,
       joint_speed:robot_q_current=12, low_fps=1, timestamp_gap=5
```

- 跟踪误差：`robot_q_current->robot_q_desired` 中位 MAE 0.0334，
  `hand_state->hand_cmd` 0.0275，`ee_state->ee_state` 0.0585（均低于 0.25 阈值）
- 1 个 episode 四路相机同时冻结（`organize_bedroom/2026_06_11_robot_8525/episode_0003`）
- 1 个 episode 帧率仅 4.16 fps 且存在约 27.8 s 时间戳空洞
- 12 个 episode 的 `robot_q_current` 瞬时速度超过 8 rad/s（试检阶段作为 warn 复核项；
  需要全量分布后进一步判断是真实快速运动还是异常跳变）
- 相机清晰度按相机分别设阈值（`color_0/1: 80`、`color_2: 40`、`color_3: 8`），
  其中 `color_2` 在部分机型上天然偏模糊，后续需要按机型/任务再做分布标定

![质检总览](assets/audit_overview.png)

![状态动作跟踪误差](assets/tracking_error.png)

## 结论与后续

1. 元数据盘点可以在 1 分钟内覆盖全部 445 个 episode，已直接定位 4 个损坏文件与标签/磁盘不一致问题。
2. 帧级质检试检 20 个最小 episode 约需 2 分钟；在扩展到全量前应先做：
   - 导出帧抽检/步长采样参数，降低全量耗时；
   - 按机型、灵巧手类型、任务分别标定相机清晰度阈值和速度阈值；
   - 把 `labels.json` 人工复筛状态与自动质检结果关联成统一验收台账。
3. 全量索引与 20 episode 试检结果均已保存在本地 `runs/`，原始数据与图像不进入 Git。
