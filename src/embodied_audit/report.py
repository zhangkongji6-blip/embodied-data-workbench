"""Write dataset index / audit artifacts and human-readable reports."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .discover import EpisodeEntry


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return _jsonable(float(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fieldnames})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(_jsonable(value), ensure_ascii=False)
    return _jsonable(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _load_plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _index_plots(summary: dict[str, Any], out_dir: Path) -> list[str]:
    plt = _load_plots()
    saved: list[str] = []
    tasks = summary.get("tasks", {})
    if tasks:
        names = list(tasks)
        readable = [tasks[n]["readable"] for n in names]
        corrupt = [tasks[n]["corrupt"] for n in names]
        fig, ax = plt.subplots(figsize=(10, max(3.0, 0.38 * len(names) + 1.2)))
        y = np.arange(len(names))
        ax.barh(y, readable, color="#2563eb", label="readable")
        ax.barh(y, corrupt, left=readable, color="#dc2626", label="corrupt")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("episodes")
        ax.set_title("G1 dataset episodes by task")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        name = "episodes_by_task.png"
        fig.savefig(out_dir / name, dpi=130)
        plt.close(fig)
        saved.append(name)
    robots = summary.get("robots", {})
    if robots:
        names = list(robots)
        counts = [robots[n]["files"] for n in names]
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.bar(names, counts, color="#059669")
        ax.set_ylabel("episodes")
        ax.set_title("G1 dataset episodes by robot / hand")
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        name = "episodes_by_robot.png"
        fig.savefig(out_dir / name, dpi=130)
        plt.close(fig)
        saved.append(name)
    return saved


def write_index_outputs(
    entries: list[EpisodeEntry],
    summary: dict[str, Any],
    out_dir: str | Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [e.to_dict() for e in entries]
    fields = [
        "task",
        "run",
        "episode_id",
        "path",
        "size_mb",
        "status",
        "error",
        "label_status",
        "meta_ok",
        "robot",
        "robot_id",
        "hand_vendor",
        "meta_date",
        "meta_version",
        "frame_count",
        "duration_s",
        "fps",
        "total_messages",
        "goal",
    ]
    _write_csv(out / "episodes.csv", rows, fields)
    _write_jsonl(out / "episodes.jsonl", rows)
    plots: list[str] = []
    if cfg.get("output", {}).get("save_plots", True):
        plots = _index_plots(summary, out)
    summary["outputs"] = {
        "episodes_csv": "episodes.csv",
        "episodes_jsonl": "episodes.jsonl",
        "summary": "summary.json",
        "report": "report.md",
        "plots": plots,
    }
    _write_json(out / "summary.json", summary)
    (out / "report.md").write_text(_index_markdown(summary), encoding="utf-8")
    return summary


def _index_markdown(summary: dict[str, Any]) -> str:
    f = summary["files"]
    fr = summary["frames"]
    lines = [
        "# G1 数据集盘点报告",
        "",
        f"- 根目录：`{summary['root']}`",
        f"- 生成时间：{summary['generated_at']}",
        "",
        "## 总览",
        "",
        f"- MCAP 文件：**{f['total']}** 个（可读 {f['readable']}，损坏 {f['corrupt']}）",
        f"- 总大小：**{f['total_size_gb']} GB**",
        f"- 有效帧数：**{fr['total']:,}**（单 episode 中位数 {fr['median']}，最小 {fr['min']}，最大 {fr['max']}）",
        f"- 总时长：**{fr['total_hours']} 小时**（单 episode 中位时长 {fr['median_duration_s']} s）",
        f"- 帧率：中位数 **{fr['median_fps']} fps**，最小 {fr['min_fps']}，最大 {fr['max_fps']}",
        "",
        "## 按任务",
        "",
    ]
    rows = []
    for task, t in summary["tasks"].items():
        rows.append(
            [
                task,
                t["files"],
                t["readable"],
                t["corrupt"],
                f"{t['frames_total']:,}",
                t["duration_hours"],
                t["median_fps"],
                ", ".join(f"{k}:{v}" for k, v in t["labels"].items()),
            ]
        )
    lines.append(
        _table(
            ["任务", "文件数", "可读", "损坏", "总帧数", "总时长(h)", "中位fps", "标签状态"],
            rows,
        )
    )
    lines += ["", "## 按机器人 / 灵巧手", ""]
    rows = []
    for robot, r in summary["robots"].items():
        rows.append(
            [robot, r["files"], f"{r['frames_total']:,}", r["duration_hours"], ", ".join(r["tasks"])]
        )
    lines.append(_table(["robot", "episode 数", "总帧数", "总时长(h)", "涉及任务"], rows))

    anomalies = summary["anomalies"]
    lines += ["", "## 异常与数据治理发现", ""]
    corrupt = anomalies["corrupt_files"]
    if corrupt:
        lines.append(f"### 损坏的 MCAP（{len(corrupt)} 个）")
        lines.append("")
        lines.append(_table(["文件", "大小(MB)", "错误"], [[c["path"], c["size_mb"], c["error"]] for c in corrupt]))
        lines.append("")
    lines.append(f"- 低帧率 episode（< {summary['config']['quality']['min_fps']} fps）：**{anomalies['low_fps_episodes_count']}** 个")
    lines.append(f"- 无帧 episode：**{len(anomalies['no_frames_episodes'])}** 个")
    lines.append(f"- 缺少 `/episode/meta` 的可读文件：**{anomalies['meta_missing_count']}** 个")
    lines.append(f"- 缺少 goal 文本的可读文件：**{anomalies['goal_missing_count']}** 个")
    lines.append("")
    lines.append("### 标签文件一致性")
    lines.append("")
    rows = []
    for a in summary["labels"]["audit"]:
        rows.append(
            [
                a["task"],
                a["labels_file"].split("/tasks/")[-1] if "/tasks/" in a["labels_file"] else a["labels_file"],
                a["label_entries"],
                a["mcaps_on_disk"],
                a["labels_without_mcap"],
                a["mcaps_without_label"],
                a["label_status_counts"],
            ]
        )
    lines.append(
        _table(
            ["任务", "labels 文件", "标签条数", "磁盘 mcap 数", "标签无对应 mcap", "mcap 无标签", "标签分布"],
            rows,
        )
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def _audit_plots(results: list[dict[str, Any]], summary: dict[str, Any], out_dir: Path) -> list[str]:
    plt = _load_plots()
    saved: list[str] = []
    verdicts = summary["verdicts"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].bar(list(verdicts), list(verdicts.values()), color=["#059669", "#d97706", "#dc2626"])
    axes[0].set_title("episode verdicts")
    axes[0].set_ylabel("episodes")
    axes[0].grid(axis="y", alpha=0.25)

    flags = summary.get("flag_counts", {})
    if flags:
        items = sorted(flags.items(), key=lambda kv: kv[1], reverse=True)[:10]
        names = [k for k, _ in items]
        values = [v for _, v in items]
        axes[1].barh(names, values, color="#2563eb")
        axes[1].invert_yaxis()
        axes[1].set_title("flag counts (top 10)")
        axes[1].tick_params(axis="y", labelsize=7)
    else:
        axes[1].text(0.5, 0.5, "no flags", ha="center", va="center")
        axes[1].set_axis_off()

    camera_names = sorted({c for r in results for c in (r.get("cameras") or {})})
    if camera_names:
        data = []
        labels = []
        for name in camera_names:
            vals = [
                r["cameras"][name]["blur"]["p05"]
                for r in results
                if name in (r.get("cameras") or {})
                and r["cameras"][name].get("blur", {}).get("p05") is not None
            ]
            if vals:
                data.append(vals)
                labels.append(name)
        if data:
            axes[2].boxplot(data)
            axes[2].set_xticks(range(1, len(labels) + 1))
            axes[2].set_xticklabels(labels)
            axes[2].set_title("per-camera blur p05 distribution")
            axes[2].set_ylabel("Laplacian variance p05")
        else:
            axes[2].set_axis_off()
    else:
        axes[2].set_axis_off()
    fig.tight_layout()
    name = "audit_overview.png"
    fig.savefig(out_dir / name, dpi=130)
    plt.close(fig)
    saved.append(name)

    tracking = summary.get("tracking", {})
    if tracking:
        fig, ax = plt.subplots(figsize=(8, 4))
        names = list(tracking)
        ax.bar(names, [tracking[n]["median_mae"] for n in names], color="#7c3aed")
        ax.set_ylabel("median MAE (rad / hand units)")
        ax.set_title("state vs action tracking error (episode-level median MAE)")
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        name = "tracking_error.png"
        fig.savefig(out_dir / name, dpi=130)
        plt.close(fig)
        saved.append(name)
    return saved


def write_audit_outputs(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    out_dir: str | Path,
    cfg: dict[str, Any],
    scope_note: str | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "quality.jsonl", results)
    csv_rows = []
    for r in results:
        tracking = r.get("tracking") or {}
        row = {
            "task": r.get("task"),
            "run": r.get("run"),
            "episode": r.get("episode"),
            "path": r.get("path"),
            "size_mb": r.get("size_mb"),
            "robot": r.get("robot"),
            "hand_vendor": r.get("hand_vendor"),
            "label_status": r.get("label_status"),
            "frames": r.get("frames"),
            "duration_s": r.get("duration_s"),
            "fps": r.get("fps"),
            "verdict": r.get("verdict"),
            "bad_reasons": r.get("bad_reasons"),
            "warn_reasons": r.get("warn_reasons"),
            "flags": r.get("flags"),
        }
        for pair in ("robot_q_current", "hand_state", "ee_state"):
            metric = tracking.get(
                {
                    "robot_q_current": "robot_q_current->robot_q_desired",
                    "hand_state": "hand_state->hand_cmd",
                    "ee_state": "ee_state->ee_state",
                }.get(pair, "")
            )
            row[f"mae_{pair}"] = metric.get("mae") if metric else None
        csv_rows.append(row)
    fields = [
        "task",
        "run",
        "episode",
        "path",
        "size_mb",
        "robot",
        "hand_vendor",
        "label_status",
        "frames",
        "duration_s",
        "fps",
        "verdict",
        "bad_reasons",
        "warn_reasons",
        "flags",
        "mae_robot_q_current",
        "mae_hand_state",
        "mae_ee_state",
    ]
    _write_csv(out / "quality.csv", csv_rows, fields)
    plots: list[str] = []
    if cfg.get("output", {}).get("save_plots", True) and results:
        plots = _audit_plots(results, summary, out)
    summary["scope_note"] = scope_note
    summary["outputs"] = {
        "quality_jsonl": "quality.jsonl",
        "quality_csv": "quality.csv",
        "summary": "summary.json",
        "report": "report.md",
        "plots": plots,
    }
    _write_json(out / "summary.json", summary)
    (out / "report.md").write_text(_audit_markdown(summary), encoding="utf-8")
    return summary


def _audit_markdown(summary: dict[str, Any]) -> str:
    v = summary["verdicts"]
    lines = [
        "# G1 episode 质检报告",
        "",
        f"- 质检 episode 数：**{summary['episodes_audited']}**",
        f"- 结论：good **{v['good']}** / warn **{v['warn']}** / bad **{v['bad']}**（good 占比 {summary['pass_rate'] * 100:.1f}%）",
    ]
    if summary.get("scope_note"):
        lines.append(f"- 选择范围：{summary['scope_note']}")
    lines += ["", "## Flag 统计", ""]
    if summary["flag_counts"]:
        lines.append(
            _table(
                ["flag", "episode 数"],
                [[k, v] for k, v in summary["flag_counts"].items()],
            )
        )
    else:
        lines.append("无 flag。")
    lines += ["", "## 按任务", ""]
    rows = []
    for task, t in summary["by_task"].items():
        rows.append([task, t["episodes"], t["good"], t["warn"], t["bad"], t["frames"]])
    lines.append(_table(["任务", "episode", "good", "warn", "bad", "总帧数"], rows))
    lines += ["", "## 状态-动作跟踪误差", ""]
    if summary["tracking"]:
        rows = []
        for pair, t in summary["tracking"].items():
            rows.append([pair, t["episodes"], t["mean_mae"], t["median_mae"], t["max_mae"]])
        lines.append(_table(["state -> action", "episode", "均 MAE", "中位 MAE", "最大 MAE"], rows))
    else:
        lines.append("无跟踪误差数据。")
    lines += ["", "## 需要复核的 episode（前若干）", ""]
    if summary["worst_episodes"]:
        rows = []
        for w in summary["worst_episodes"]:
            rows.append([w["task"], w["run"], w["episode"], w["verdict"], ", ".join(w["flags"])])
        lines.append(_table(["任务", "run", "episode", "结论", "flags"], rows))
    else:
        lines.append("无。")
    lines.append("")
    return "\n".join(lines) + "\n"
