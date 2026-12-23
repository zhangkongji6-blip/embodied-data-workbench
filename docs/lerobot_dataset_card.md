# LeRobot 数据集卡片：G1 make_the_bed ACT 子集（本地）

## 概述

这是从本机 Unitree G1 数据中筛选出的第一个可训练子集，按 LeRobot v3.0 格式导出，
用于验证“原始 MCAP → 质检筛选 → LeRobot 数据集 → 模型输入”链路。

导出文件位于本地 `runs/lerobot_g1_make_the_bed_subset/`（不提交到 Git），
总计约 34 MB。

| 项目 | 值 |
| --- | --- |
| 源数据 | `~/wbc_pico_record/data/tasks/make_the_bed/yaochuang_73/` |
| 任务文本 | Pull the two corners of the quilt flat and make the bed tidy. |
| 机器人 / 灵巧手 | `11944 brainco` |
| 审核筛选 | 候选 episode 逐帧复检，仅保留 `verdict=good` 的 8 个 episode；4 个 `joint_speed` warn 被排除 |
| 导出分支/提交 | `embodied-data-workbench` main 分支（见仓库提交历史） |
| 数据集格式 | LeRobot `v3.0`（parquet + AV1 mp4） |

## schema

| 特征 | 类型 | 形状 | 说明 |
| --- | --- | --- | --- |
| `observation.images.color_0` | video | 240×320×3 | 头/全景相机，RGB，320×240 缩略 |
| `observation.images.color_1` | video | 240×320×3 | RGB |
| `observation.images.color_2` | video | 240×320×3 | RGB |
| `observation.images.color_3` | video | 240×320×3 | RGB |
| `observation.state` | float32 | 48 | `robot_q_current`(36) + `hand_state`(12) |
| `action` | float32 | 48 | `robot_q_desired`(36) + `hand_cmd`(12) |
| `task` | string | — | 元数据 goal 文本（导出时记入 frames） |
| 时间 | — | — | 10 fps，frame_index 由 LeRobot 自动生成 |

每条 episode 导出长度：243–277 帧（约 24–28 秒），8 个 episode 共 **2,120 帧**。

## 预处理与标定

- 原始帧约 26–30 fps，按最近时间戳重采样到 **10 fps**
- 4 路相机由 640×480 缩放到 **320×240**（保持 4:3，RGB 顺序）
- 状态/动作由 `states/actions` 数值向量拼接，丢弃 `ee_state`（当前 ACT 基线不使用）
- 视频用 pyav/libsvtav1 编码（CRF 30，yuv420p）
- 选择范围为 `make_the_bed` + `11944 brainco`，按文件体积从小到大逐帧复检，取前 8 个 good

## 校验结果

使用 LeRobot 0.7.1 读取本地数据集成功：

```text
len 2120 episodes 8 fps 10
observation.state: [48] float32
action: [48] float32
observation.images.color_0..3: [3, 240, 320] float32
tasks: Pull the two corners of the quilt flat and make the bed tidy.
```

导出统计（`runs/lerobot_g1_make_the_bed_export.json`）：

- 请求 8 个 episode，导出 8 个，失败 0 个
- 导出 2,120 帧；各 episode：253/243/261/276/269/266/277/275 帧
- LeRobot 校验 `loaded: true`

## ACT 前向 smoke test（CPU）

使用 LeRobot 0.7.1 的 ACT policy 构造小尺寸模型（chunk_size=8、dim_model=64、
2 层 encoder、无 VAE、不下载预训练骨干权重），从导出数据集取一帧观测和未来 8 帧动作，
拼成 batch 后 CPU 前向成功：参数量约 1,130 万，输出 `l1_loss≈0.47`（随机初始化，会浮动），
耗时约 0.1 秒。
复现脚本：`scripts/act_smoke.py`。

> 说明：LeRobot 0.7.1 在导入 `lerobot.policies` 时会加载 praxis 策略，那里调用
> `torch.compile` 使用了 torch 2.7–2.9 CPU 版本不接受的 `test_configs.*` 选项。
> `act_smoke.py` 里用一个很窄的兼容补丁过滤该选项后再导入，ACT 本身不受影响。

## 复现

```bash
cd embodied-data-workbench
export PYTHONPATH="$PWD/src"
export HF_HOME="$PWD/hf_cache"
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

需要 Python ≥ 3.12 环境与 LeRobot 0.7.1（CPU 版 torch 即可，不需要 GPU）。
详细依赖见 README 的“LeRobot 导出”章节。

## 限制与注意

- 只有 8 个 episode、单任务、单机型，只能作为链路验证/小规模 smoke test，不能当成正式训练集
- 10 fps 与 320×240 是为 CPU 和仓库演示做的降采样；正式训练应评估原始 30 fps、640×480 或 224×224 配置
- 动作是遥操作目标关节位置，不是末端执行器笛卡尔动作；`ee_state` 暂未使用
- 数据来自本地采集，原始图像和导出数据集都不进入 Git；公开前请确认无隐私/授权问题
- 这台主机没有 NVIDIA GPU，不适合做完整 ACT 训练；可在 GPU 机器上继续使用同一份导出脚本
