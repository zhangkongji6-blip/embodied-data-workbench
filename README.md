# Embodied Data Workbench

Unitree G1 遥操作数据集的 **全量索引 → 标签对账 → 数据质量门禁 → 验收报告** 工具链。
和姐妹项目 [r1lite-data-pipeline](https://github.com/zhangkongji6-blip/r1lite-data-pipeline) 一起，
覆盖从机器人数据采集、质检到数据集管理的完整数据工程流程。

项目地址：https://github.com/zhangkongji6-blip/embodied-data-workbench

> 状态：已完成 G1 全量 445 个 MCAP 的元数据盘点；完成 20 个最小 episode 的帧级质检试检。
> 原始数据（约 182 GB）不进入 Git，仅发布代码、聚合统计与演示图表。

## 为什么做这个项目

真实 G1 采集目录里混着多个任务、多个机器人、两种灵巧手（inspire / brainco）和不同日期的运行；
连续采集还会产生损坏的 MCAP、时间戳断层、低帧率片段、冻结相机、标签与磁盘文件不一致等问题。
这个项目把这些工作变成可重复执行的命令：

- `index`：在所有 episode 上快速读取 `/episode/meta` 与 MCAP 摘要，生成
  `episodes.csv/jsonl`、数据集汇总 `summary.json/report.md`，并和每个任务的 `labels.json` 对账；
- `audit`：对选定 episode 逐帧解析 `/whole_body/frame`，计算每路相机清晰度/亮度/冻结/解码失败、
  时间戳断层、低帧率、关节速度异常、NaN/Inf，以及 `state -> action` 跟踪误差（MAE、
  最差维度），输出 go/warn/bad 结论与复核清单；
- 内置合成 G1 数据集生成器，不需要真实数据即可端到端测试。

## 输入数据格式

G1 遥操作 MCAP 包含两个 channel：

- `/episode/meta`（JSON）：`info.robot`（如 `10266 inspire`）、`date`、`image/depth` 参数、
  `joint_names`，以及 `text.goal/desc/steps`
- `/whole_body/frame`（JSON）：`idx`、`sample_time_ns`、`colors.color_0..3`（Base64 JPEG）、
  `states`（`robot_q_current` 36 维、`hand_state` 12 维、`ee_state` 12 维）、
  `actions`（`robot_q_desired` 36 维、`hand_cmd` 12 维、`ee_state` 12 维）

数据集根目录示例：`~/wbc_pico_record/data/tasks/<task>/<run>/episode_*.mcap`，
每个任务目录下可有 `labels.json`。

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1) 全量元数据盘点（不读图像帧，速度快）
python3 -m embodied_audit index ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_index

# 2) 选 20 个最小 episode 做帧级质检
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_pilot --limit 20 --select smallest

# 3) 测试（合成数据集）
python3 -m pytest -q
```

输出：

- 索引：`episodes.csv`、`episodes.jsonl`、`summary.json`、`report.md`、`episodes_by_task.png`、`episodes_by_robot.png`
- 质检：`quality.csv`、`quality.jsonl`、`summary.json`、`report.md`、`audit_overview.png`、`tracking_error.png`

## 真实数据盘点发现（2026-12-23）

- **445 个 MCAP、182.53 GB**：可读 441 个，损坏 4 个（约 3.2 GB）
- 有效帧 **834,131** 帧，总时长 **8.84 小时**；单 episode 帧数中位 946，帧率中位 26.67 fps
- 任务分布：`make_the_bed` 164、`pick_drink_and_snack_from_store_721` 116、
  `prepare_breakfast` 112、`shop_for_daily_items` 35、`organize_bedroom` 13、
  `walk_to_table_put_cups_and_rack_plates_in_dishwasher` 5
- 机型/灵巧手 6 种组合：`11944 brainco`、`8525 brainco`、`10266 inspire`、`8720 brainco`、
  `10266 brainco`、`7297 inspire`
- **标签对账**：445 个 MCAP 中只有 249 个有标签状态且全部为 `unreviewed`，196 个无标签；
  多个任务的 `labels.json` 存在无对应文件的旧条目，`organize_shoe_rack` 有 3 条标签但磁盘 0 个 MCAP

### 20 个最小 episode 的帧级试检

```text
Audited 20 episodes: good 6, warn 14, bad 0
Flags: blur:color_0=1, blur:color_2=2, frozen:color_0..3=1 each,
       joint_speed:robot_q_current=12, low_fps=1, timestamp_gap=5
```

- 跟踪误差中位 MAE：`robot_q_current->robot_q_desired` 0.0334、`hand_state->hand_cmd` 0.0275、`ee_state->ee_state` 0.0585
- 发现 1 个 episode 四路相机全部冻结、1 个 episode 仅 4.16 fps 且有 27.8 s 时间戳空洞
- 详细记录、标定说明与图表见 [docs/g1_dataset_audit.md](docs/g1_dataset_audit.md)

![按任务统计](docs/assets/episodes_by_task.png)

![质检总览](docs/assets/audit_overview.png)

## 项目结构

```
embodied-data-workbench/
├── configs/g1.yaml              # 数据集路径、逐相机阈值、质量门禁配置
├── docs/g1_dataset_audit.md     # 实测盘点与试检记录
├── docs/assets/                 # 演示图表
├── src/embodied_audit/
│   ├── discover.py              # episode 发现、meta 读取、标签对账、全量索引
│   ├── audit.py                 # 帧级质检与 state->action 跟踪误差
│   ├── report.py                # CSV/JSON/Markdown 与图表输出
│   ├── synthetic.py             # 合成 G1 MCAP 数据集（好/警告/损坏三类）
│   ├── config.py / cli.py
└── tests/test_audit.py          # 端到端测试
```

## 质量门禁口径

- **bad（拒收/优先修复）**：损坏 MCAP、无帧、解码失败比例超限、时间戳非单调、状态/动作含 NaN/Inf、完全静止 episode
- **warn（需复核）**：低帧率、时间戳断层、相机模糊/过亮过暗/冻结/丢帧、`robot_q_current` 或 `hand_state` 速度超阈、跟踪误差 MAE 超阈
- **good**：无上述问题

所有阈值都在 `configs/g1.yaml` 中集中配置；试检结果仅代表 20 个最小 episode，
全量质检前还需要按机型/任务标定阈值并加入帧采样选项。

## 数据与合规

原始 MCAP、图像和 labels 数据均只保存在本地，`.gitignore` 已忽略 `data/`、`runs/` 与 `*.mcap`；
本仓库只提交代码、聚合统计和图表。公开前请确认原始数据不含个人隐私或未授权的敏感信息。

## Roadmap

- [x] 全量 445 个 MCAP 元数据索引（<1 分钟）
- [x] labels.json 一致性与损坏文件审计
- [x] 逐帧质检 + 跟踪误差 + 合成数据测试（20 episode 试检）
- [ ] 按机型/相机标定阈值，增加采样/步长以支持全量质检
- [ ] HTML 数据集看板与筛选导出（LeRobot/HDF5 等）
- [ ] 与 R1 Lite 管线共享统一 episode schema

## License

MIT
