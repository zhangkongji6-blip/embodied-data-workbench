# Dataset Card: Unitree G1 Whole-Body Teleoperation (Local)

## 概述

本卡片描述本机两份用于具身数据工程研究的 Unitree G1 遥操作采集数据，以及配套的自动质检结果。
原始数据仅保存在本地，不随仓库分发。

| 项目 | 值 |
| --- | --- |
| 名称 | Unitree G1 whole-body teleoperation dataset（本地采集汇总） |
| 日期范围（元数据） | 2026-06 至 2026-10（具体以各 episode `info.date` 为准） |
| 采集方式 | Pico VR 遥操作（XRoboToolkit），含 Inspire / BrainCo 灵巧手 |
| 数据格式 | MCAP，JSON schema；`/episode/meta` + `/whole_body/frame` |
| 数据根目录 | `~/wbc_pico_record/data/tasks`、`~/wbc_pico_new/data` |
| 盘点/质检时间 | 2026-12-23 |
| 代码版本 | `embodied-data-workbench` 仓库 `main` 分支 |

## 组成

| 数据集 | 文件 | 可读 | 损坏 | 大小 (GB) | 帧数 | 时长 (h) | 标签 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wbc_pico_record/data/tasks` | 445 | 441 | 4 | 182.53 | 834,131 | 8.84 | `labels.json`（249 / 445 有状态） |
| `wbc_pico_new/data` | 27 | 26 | 1 | 9.31 | 83,289 | 0.77 | 无 |
| **合计** | **472** | **467** | **5** | **191.84** | **917,420** | **9.61** | |

- 任务：`make_the_bed` 164、`pick_drink_and_snack_from_store_721` 116、
  `prepare_breakfast` 112、`shop_for_daily_items` 35、`organize_bedroom` 13、
  `walk_to_table_put_cups_and_rack_plates_in_dishwasher` 5、
  `default_task` 3、`make_the_washbasin_inspire` 24
- 机器人 / 灵巧手：`11944 brainco`、`8525 brainco`、`10266 inspire`、`8720 brainco`、
  `10266 brainco`、`7297 inspire`、`8730 inspire`
- 帧率中位数：`wbc_pico_record` 26.67 fps（范围 4.19–29.86），`wbc_pico_new` 29.90 fps

## 模态与字段

| 模态 | 字典键 | 维度/规格 | 备注 |
| --- | --- | --- | --- |
| RGB 图像 | `colors.color_0..color_3` | 640×480，30 fps（meta 声明） | Base64 JPEG；`wbc_pico_new` 同样 4 路 |
| 深度 | `depths` | meta 声明 640×480@30 | 样本质检中为空字典，未作为有效模态使用 |
| 状态 | `robot_q_current` | 36 | 关节当前位置 |
| 状态 | `hand_state` | 12 | 灵巧手状态 |
| 状态 | `ee_state` | 12 | 仅 `wbc_pico_record` 出现 |
| 动作 | `robot_q_desired` | 36 | 仅 `wbc_pico_record` |
| 动作 | `hand_cmd` | 12 | 两个数据集都有 |
| 动作 | `ee_state` | 12 | 仅 `wbc_pico_record` |
| 动作 | `frame` | 82 | 仅 `wbc_pico_new`（Pico 原始姿态动作） |
| 元数据 | `/episode/meta` | JSON | `info.robot/date/image/depth/joint_names`、`text.goal/desc/steps` |

`wbc_pico_record` 支持三组 state/action 跟踪误差计算；
`wbc_pico_new` 的 `actions.frame` 不是机器人关节目标，因此只计算 `hand_state -> hand_cmd`。

## 标签与验收状态

- `wbc_pico_record` 的 `labels.json` 中：249 个 episode 标为 `unreviewed`，196 个没有标签状态
- 标签文件与磁盘明显不一致：例如 `make_the_bed` 152 条标签无对应 mcap、150 个 mcap 无标签；
  `organize_shoe_rack` 有 3 条 normal/good 标签但磁盘 0 个 mcap
- 标签仅表示人工复筛/验收状态，不是任务成功或失败的真实标注
- `wbc_pico_new` 没有标签文件

## 质量摘要（30 个标定样本）

- 30 个 episode（覆盖 7 种机器人/灵巧手组合）：**good 7 / warn 23 / bad 0**
- `wbc_pico_record` 20 个最小 episode：good 6 / warn 14 / bad 0
- `wbc_pico_new` 4 个最小 episode：good 0 / warn 4 / bad 0
- 主要复核项：`joint_speed:robot_q_current`（20 个 episode）、相机冻结、时间戳断层（5 个）、
  低帧率（1 个）、`blur:color_2`（2 个）、`blur:color_0`（1 个）
- 跟踪误差中位 MAE（20 个 `wbc_pico_record` 样本）：robot 0.0334、hand 0.0275、ee 0.0585
- 扩大步长质检（`--frame-stride 5`）：`wbc_pico_record` 最小 50 个 episode
  good 41 / warn 9 / bad 0；`wbc_pico_new` 全部 27 个 good 21 / warn 5 / bad 1
  （1 个损坏 MCAP）；步长质检会跳过时间戳断层判定并平滑瞬时速度峰值
- 逐相机/逐机器人标定阈值和典型案例详见 [g1_dataset_audit.md](g1_dataset_audit.md)

## 已知问题与限制

1. **5 个损坏 MCAP**（约 3.5 GB），无法读取；详见盘点报告
2. **大量标签缺失/过期**，不能直接将 `labels.json` 当数据清单
3. 逐帧质检覆盖 30 个样本；步长 5 采样质检覆盖 50 个 record episode 与全部 27 个
   new episode；全量 445 个 record episode 尚未做帧级质检
4. 现有阈值为小样本初始标定（每个机型 2–9 个 episode），`warn` 偏多，适合人工复核队列
5. 深度、触觉、音频字段在采样 episode 中未发现有效内容
6. 原始数据可能包含现场环境、人员等画面信息，不应公开分发；公开产物仅限代码与聚合统计

## 使用建议

- 适合做具身数据工程、数据质检、标签治理、数据集卡片与索引管理练习
- 可用于后续 VLA / 模仿学习训练前的数据筛选：先运行 `index` 与 `audit`，再按 verdict 与标签状态导出子集
- 不建议未经清洗直接用于模型训练

## 复现与维护

```bash
python3 -m embodied_audit index ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_index
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_pilot --limit 20 --select smallest
python3 -m pytest -q
```

原始数据路径、标签和质检阈值都在 `configs/g1.yaml` 中集中管理。
