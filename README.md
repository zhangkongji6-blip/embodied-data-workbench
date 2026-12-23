# Embodied Data Workbench

Unitree G1 遥操作数据集的 **全量索引 → 标签对账 → 数据质量门禁 → 验收报告** 工具链。
和姐妹项目 [r1lite-data-pipeline](https://github.com/zhangkongji6-blip/r1lite-data-pipeline) 一起，
覆盖从机器人数据采集、质检到数据集管理的完整数据工程流程。

项目地址：https://github.com/zhangkongji6-blip/embodied-data-workbench

> 状态：已完成两份 G1 数据集共 472 个 MCAP 的全量盘点（467 可读、5 损坏）；
> 完成覆盖全部 7 种机器人/灵巧手组合的 30 个 episode 帧级质检试检，并建立逐机器人相机阈值。
> 原始数据（约 192 GB）不进入 Git，仅发布代码、聚合统计与演示图表。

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

说明：`~/wbc_pico_new/data` 是另一代采集，同样是 `/whole_body/frame`，但动作侧只有
`actions.frame`（82 维 Pico 原始动作）+ `hand_cmd`，状态侧没有 `ee_state`，因此只有
`hand_state -> hand_cmd` 可做跟踪误差检查；工具会按字段存在性自动处理。

数据集根目录示例：`~/wbc_pico_record/data/tasks/<task>/<run>/episode_*.mcap`（带 `labels.json`），
以及 `~/wbc_pico_new/data/<task>/<date>/episode_*.mcap`（无标签）。

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1) 全量元数据盘点（不读图像帧，速度快）
python3 -m embodied_audit index ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_index
python3 -m embodied_audit index ~/wbc_pico_new/data \
  --config configs/g1.yaml --out runs/g1_new_index

# 2) 选 20 个最小 episode 做帧级质检（也可用 --task / --robot 过滤）
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_pilot --limit 20 --select smallest

# 3) 无真机数据时生成合成数据集并体验全流程
python3 -m embodied_audit synthetic runs/synthetic_g1
python3 -m embodied_audit index runs/synthetic_g1 --config configs/g1.yaml --out runs/synthetic_index
python3 -m embodied_audit audit runs/synthetic_g1 --config configs/g1.yaml --out runs/synthetic_audit

# 4) 更大范围扫描可降低解码开销（每 N 帧抽检；跳过时间戳断层判定）
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_strided --limit 50 --frame-stride 5

# 5) 测试（合成数据集）
python3 -m pytest -q
```

## LeRobot v3 数据集导出（ACT 训练前链路）

需要独立的 Python ≥ 3.12 环境（LeRobot 0.7.1 要求）和 `lerobot[dataset]`；CPU 版 torch 即可：

```bash
python3 -m venv .venv-lerobot && source .venv-lerobot/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
pip install "lerobot[dataset]==0.7.1" mcap pyyaml tqdm matplotlib pytest
export PYTHONPATH="$PWD/src"
export HF_HOME="$PWD/hf_cache"

# 1) 对候选做逐帧复检，只留 verdict=good
python3 -m embodied_audit audit ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml --out runs/g1_audit_export_selection \
  --task make_the_bed --robot "11944 brainco" --limit 12 --select smallest

# 2) 导出 8 个 good episode 为 LeRobot v3 数据集
python3 -m embodied_audit export-lerobot ~/wbc_pico_record/data/tasks \
  --config configs/g1.yaml \
  --quality-jsonl runs/g1_audit_export_selection/quality.jsonl \
  --verdict good --task make_the_bed --robot "11944 brainco" \
  --max-episodes 8 --select smallest --fps 10 \
  --image-width 320 --image-height 240 \
  --out runs/lerobot_g1_make_the_bed_subset \
  --repo-id zhangkongji6-blip/g1_make_the_bed_act_subset \
  --summary-out runs/lerobot_g1_make_the_bed_export.json
```

本机实测：**8/8 episode、2,120 帧、约 34 MB**，LeRobot 0.7.1 回读成功
（`observation.state`/`action` 为 48 维，4 路视频 `3×240×320`）。
数据集 schema、筛选依据和限制见 [docs/lerobot_dataset_card.md](docs/lerobot_dataset_card.md)。

### ACT 模型输入 smoke test（CPU）

```bash
# 在 .venv-lerobot 中，使用导出的本地数据集
python scripts/act_smoke.py \
  --dataset-root runs/lerobot_g1_make_the_bed_subset \
  --repo-id zhangkongji6-blip/g1_make_the_bed_act_subset
```

本机结果：加载 2,120 帧数据集，创建小尺寸 ACT policy（约 1,130 万参数），
构造 `observation.images.color_0..3 [1,3,240,320]`、`observation.state [1,48]`、
`action [1,8,48]` 的 batch，CPU 前向通过并返回 `l1_loss`（随机初始化下约 0.47，
每次运行会有浮动）。
这只是链路验证，不代表训练效果；正式训练需要 GPU 与更多 episode。

输出：

- 索引：`episodes.csv`、`episodes.jsonl`、`summary.json`、`report.md`、`episodes_by_task.png`、`episodes_by_robot.png`
- 质检：`quality.csv`、`quality.jsonl`、`summary.json`、`report.md`、`audit_overview.png`、`tracking_error.png`

## 真实数据盘点发现（2026-12-23）

- **两份数据合计 472 个 MCAP、191.84 GB**：可读 467 个，损坏 5 个（约 3.5 GB）
  - `wbc_pico_record/data/tasks`：445 个（441 可读 / 4 损坏）、182.53 GB、834,131 帧、8.84 小时
  - `wbc_pico_new/data`：27 个（26 可读 / 1 损坏）、9.31 GB、83,289 帧、0.77 小时
- 合计有效帧 **917,420** 帧、总时长 **9.61 小时**；`record` 帧率中位 26.67 fps，`new` 中位 29.90 fps
- 任务分布：`make_the_bed` 164、`pick_drink_and_snack_from_store_721` 116、
  `prepare_breakfast` 112、`shop_for_daily_items` 35、`organize_bedroom` 13、
  `walk_to_table_put_cups_and_rack_plates_in_dishwasher` 5、`default_task` 3、`make_the_washbasin_inspire` 24
- 机型/灵巧手 7 种组合：`11944 brainco`、`8525 brainco`、`10266 inspire`、`8720 brainco`、
  `10266 brainco`、`7297 inspire`、`8730 inspire`
- **标签对账**：445 个 MCAP 中只有 249 个有标签状态且全部为 `unreviewed`，196 个无标签；
  多个任务的 `labels.json` 存在无对应文件的旧条目，`organize_shoe_rack` 有 3 条标签但磁盘 0 个 MCAP
- `wbc_pico_new` 没有任何标签文件；两代数据 schema 不同（`actions.frame` 82 维 vs `robot_q_desired` 36 维）

### 帧级试检（20 个 record 最小 episode + 4 个 new 最小 episode + 6 个补充样本）

```text
Audited 20 episodes (record smallest): good 6, warn 14, bad 0
Flags: blur:color_0=1, blur:color_2=1, frozen:color_0..3=1 each,
       joint_speed:robot_q_current=12, low_fps=1, timestamp_gap=5
Audited 4 episodes (new smallest): good 0, warn 4, bad 0 (four cameras frozen, joint_speed)
Calibration sample (30 episodes, all 7 robot/hand combos): good 7, warn 23, bad 0
```

- 跟踪误差中位 MAE：`robot_q_current->robot_q_desired` 0.0334、`hand_state->hand_cmd` 0.0275、`ee_state->ee_state` 0.0585
- 发现 1 个 episode 四路相机全部冻结、1 个 episode 仅 4.16 fps 且有 27.8 s 时间戳空洞
- 已按机器人/灵巧手建立逐相机清晰度阈值（7 个机型 profile，见 `configs/g1.yaml`）
- **扩大采样验证**：`--frame-stride 5` 扫描 `wbc_pico_record` 最小 50 个 episode：
  good 41 / warn 9 / bad 0（约 1.5 分钟）；扫描 `wbc_pico_new` 全部 27 个：
  good 21 / warn 5 / bad 1（1 个损坏文件 `load_error`，约 3.9 分钟）
- 详细记录、标定说明与图表见 [docs/g1_dataset_audit.md](docs/g1_dataset_audit.md)
- 数据集卡片见 [docs/dataset_card.md](docs/dataset_card.md)

![按任务统计](docs/assets/episodes_by_task.png)

![质检总览](docs/assets/audit_overview.png)

## 项目结构

```
embodied-data-workbench/
├── configs/g1.yaml              # 数据集路径、逐相机阈值、质量门禁配置
├── docs/g1_dataset_audit.md     # 实测盘点与试检记录
├── docs/dataset_card.md         # G1 数据集卡片
├── docs/assets/                 # 演示图表
├── src/embodied_audit/
│   ├── discover.py              # episode 发现、meta 读取、标签对账、全量索引
│   ├── audit.py                 # 帧级质检与 state->action 跟踪误差
│   ├── report.py                # CSV/JSON/Markdown 与图表输出
│   ├── lerobot_export.py        # G1 MCAP → LeRobot v3 数据集导出
│   ├── synthetic.py             # 合成 G1 MCAP 数据集（好/警告/损坏三类）
│   ├── config.py / cli.py
├── scripts/act_smoke.py         # LeRobot 数据集 + ACT 前向 smoke test
├── docs/lerobot_dataset_card.md # 导出子集的数据集卡片
└── tests/                       # 端到端测试（含导出与抽样）
```

## 质量门禁口径

- **bad（拒收/优先修复）**：损坏 MCAP、无帧、解码失败比例超限、时间戳非单调、状态/动作含 NaN/Inf、完全静止 episode
- **warn（需复核）**：低帧率、时间戳断层、相机模糊/过亮过暗/冻结/丢帧、`robot_q_current` 或 `hand_state` 速度超阈、跟踪误差 MAE 超阈
- **good**：无上述问题

所有阈值都在 `configs/g1.yaml` 中集中配置（含逐机器人 `robot_profiles`）；
试检结果仅代表 30 个标定/试检 episode，仍需要更大样本和帧采样策略支持全量帧级质检。

## 数据与合规

原始 MCAP、图像和 labels 数据均只保存在本地，`.gitignore` 已忽略 `data/`、`runs/` 与 `*.mcap`；
本仓库只提交代码、聚合统计和图表。公开前请确认原始数据不含个人隐私或未授权的敏感信息。

## Roadmap

- [x] 两份数据共 472 个 MCAP 全量元数据索引（<1 分钟）
- [x] labels.json 一致性与损坏文件审计
- [x] 逐帧质检 + 跟踪误差 + 合成数据测试（30 episode 试检）
- [x] 按机型/相机标定清晰度阈值（7 个机器人 profile）
- [x] 增加 `--frame-stride` 帧采样，降低大范围质检开销
- [x] 用 `--frame-stride 5` 验证 50 个 record + 全部 27 个 new episode 的扫描
- [ ] 对全量 445 个 record episode 执行更高效的帧级质检
- [ ] HTML 数据集看板与筛选导出（LeRobot/HDF5 等）
- [ ] 与 R1 Lite 管线共享统一 episode schema

## License

MIT
