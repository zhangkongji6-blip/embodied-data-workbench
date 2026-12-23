"""Discover G1 episodes, read MCAP metadata and audit label files."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcap.reader import make_reader


class AuditError(RuntimeError):
    """User-facing audit error."""


@dataclass
class EpisodeEntry:
    task: str
    run: str
    episode_id: str
    path: str
    size_bytes: int
    label_status: str | None = None
    label_key: str | None = None
    status: str = "unknown"
    error: str | None = None
    meta_ok: bool = False
    meta_count: int = 0
    frame_count: int = 0
    total_messages: int = 0
    duration_s: float = 0.0
    fps: float = 0.0
    start_time_ns: int | None = None
    end_time_ns: int | None = None
    robot: str | None = None
    robot_id: str | None = None
    hand_vendor: str | None = None
    meta_date: str | None = None
    meta_version: str | None = None
    goal: str | None = None
    desc: str | None = None
    steps: str | None = None
    image_spec: dict[str, Any] = field(default_factory=dict)
    depth_spec: dict[str, Any] = field(default_factory=dict)
    audio_spec: dict[str, Any] = field(default_factory=dict)
    joint_names: dict[str, list[str]] = field(default_factory=dict)

    @property
    def size_mb(self) -> float:
        return round(self.size_bytes / 1e6, 2)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["size_mb"] = self.size_mb
        return data


def discover_episode_paths(root: str | Path, cfg: dict[str, Any]) -> tuple[Path, list[Path]]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise AuditError(f"dataset root does not exist: {root_path}")
    pattern = cfg["dataset"]["mcap_glob"]
    paths = sorted(root_path.glob(pattern))
    return root_path, paths


def _label_status(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("status", "label", "quality", "review_status"):
            if key in value:
                return str(value[key])
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def load_label_files(root: Path, cfg: dict[str, Any]) -> dict[Path, dict[str, Any]]:
    """Load labels.json files placed directly in task directories."""
    filename = cfg["dataset"]["labels_filename"]
    result: dict[Path, dict[str, Any]] = {}
    for path in sorted(root.glob(f"*/{filename}")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - malformed label file stays visible as absent
            continue
        if isinstance(data, dict):
            result[path.parent] = {"path": path, "entries": data}
    return result


def _find_label(
    path: Path,
    root: Path,
    label_files: dict[Path, dict[str, Any]],
) -> tuple[str | None, str | None]:
    current = path.parent
    while True:
        if current in label_files:
            key = path.relative_to(current).with_suffix("").as_posix()
            entries = label_files[current]["entries"]
            return _label_status(entries.get(key)), key
        if current == root or current == current.parent:
            break
        current = current.parent
    return None, None


def _parse_robot(raw: str | None) -> tuple[str | None, str | None]:
    if not raw:
        return None, None
    parts = str(raw).strip().split()
    if len(parts) >= 2:
        return parts[0], " ".join(parts[1:])
    return parts[0], None


def _count_from_summary(
    summary: Any, frame_topic: str, meta_topic: str
) -> dict[str, Any] | None:
    if summary is None or summary.statistics is None:
        return None
    stats = summary.statistics
    counts: dict[str, int] = {}
    for channel_id, count in stats.channel_message_counts.items():
        channel = summary.channels.get(channel_id)
        if channel is not None:
            counts[channel.topic] = counts.get(channel.topic, 0) + int(count)
    return {
        "frame_count": counts.get(frame_topic, 0),
        "meta_count": counts.get(meta_topic, 0),
        "total_messages": int(stats.message_count),
        "start_time_ns": int(stats.message_start_time),
        "end_time_ns": int(stats.message_end_time),
    }


def probe_episode(
    path: Path,
    root: Path,
    cfg: dict[str, Any],
    label_files: dict[Path, dict[str, Any]],
) -> EpisodeEntry:
    rel = path.relative_to(root)
    task = rel.parts[0] if len(rel.parts) > 1 else root.name
    run = path.parent.name
    label_status, label_key = _find_label(path, root, label_files)
    entry = EpisodeEntry(
        task=task,
        run=run,
        episode_id=path.stem,
        path=str(path),
        size_bytes=path.stat().st_size,
        label_status=label_status,
        label_key=label_key,
    )
    meta_topic = cfg["dataset"]["meta_topic"]
    frame_topic = cfg["dataset"]["frame_topic"]

    try:
        with open(path, "rb") as fh:
            reader = make_reader(fh)
            meta: dict[str, Any] | None = None
            try:
                for _schema, _channel, message in reader.iter_messages(topics=meta_topic):
                    meta = json.loads(message.data)
                    break
            except Exception as exc:  # noqa: BLE001
                raise AuditError(str(exc)) from exc

            summary = reader.get_summary()
            counts = _count_from_summary(summary, frame_topic, meta_topic)
            if counts is None:
                # Unindexed MCAP: one full pass to count frame messages and time span.
                frame_count = 0
                total = 0
                start_ns: int | None = None
                end_ns: int | None = None
                for _schema, channel, message in reader.iter_messages():
                    total += 1
                    start_ns = message.log_time if start_ns is None else min(start_ns, message.log_time)
                    end_ns = message.log_time if end_ns is None else max(end_ns, message.log_time)
                    if channel.topic == frame_topic:
                        frame_count += 1
                    elif channel.topic == meta_topic and meta is None:
                        meta = json.loads(message.data)
                counts = {
                    "frame_count": frame_count,
                    "meta_count": 1 if meta is not None else 0,
                    "total_messages": total,
                    "start_time_ns": start_ns,
                    "end_time_ns": end_ns,
                }
    except Exception as exc:  # noqa: BLE001 - corrupt MCAP must stay in the report
        entry.status = "corrupt"
        entry.error = f"{type(exc).__name__}: {exc}"[:300]
        return entry

    entry.status = "ok"
    entry.frame_count = int(counts["frame_count"])
    entry.meta_count = int(counts["meta_count"])
    entry.total_messages = int(counts["total_messages"])
    entry.start_time_ns = counts["start_time_ns"]
    entry.end_time_ns = counts["end_time_ns"]
    if entry.start_time_ns is not None and entry.end_time_ns is not None:
        entry.duration_s = max(0.0, (entry.end_time_ns - entry.start_time_ns) / 1e9)
    if entry.duration_s > 0:
        entry.fps = entry.frame_count / entry.duration_s

    if isinstance(meta, dict):
        entry.meta_ok = True
        info = meta.get("info") or {}
        text = meta.get("text") or {}
        entry.robot = info.get("robot")
        entry.robot_id, entry.hand_vendor = _parse_robot(entry.robot)
        entry.meta_date = info.get("date")
        entry.meta_version = info.get("version")
        entry.goal = text.get("goal")
        entry.desc = text.get("desc")
        entry.steps = text.get("steps")
        entry.image_spec = info.get("image") or {}
        entry.depth_spec = info.get("depth") or {}
        entry.audio_spec = info.get("audio") or {}
        joint_names = info.get("joint_names") or {}
        if isinstance(joint_names, dict):
            entry.joint_names = {
                str(k): [str(x) for x in (v or [])]
                for k, v in joint_names.items()
            }
    return entry


def _median(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 4) if values else None


def summarize_index(
    entries: list[EpisodeEntry],
    root: Path,
    label_files: dict[Path, dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    ok = [e for e in entries if e.status == "ok"]
    readable = [e for e in ok if e.frame_count > 0]
    status_counts = Counter(e.status for e in entries)
    label_counts = Counter(e.label_status or "(none)" for e in entries)
    by_task: dict[str, Any] = {}
    for task in sorted({e.task for e in entries}):
        group = [e for e in entries if e.task == task]
        good = [e for e in group if e.status == "ok"]
        with_frames = [e for e in good if e.frame_count > 0]
        by_task[task] = {
            "files": len(group),
            "readable": len(good),
            "corrupt": len(group) - len(good),
            "frames_total": sum(e.frame_count for e in with_frames),
            "duration_hours": round(sum(e.duration_s for e in with_frames) / 3600, 3),
            "median_frames": _median([float(e.frame_count) for e in with_frames]),
            "median_duration_s": _median([e.duration_s for e in with_frames]),
            "median_fps": _median([e.fps for e in with_frames if e.fps > 0]),
            "robots": dict(Counter(e.robot for e in group if e.status == "ok")),
            "labels": dict(Counter(e.label_status or "(none)" for e in group)),
        }

    by_robot: dict[str, Any] = {}
    for robot in sorted({e.robot for e in ok if e.robot}):
        group = [e for e in ok if e.robot == robot]
        by_robot[robot] = {
            "files": len(group),
            "frames_total": sum(e.frame_count for e in group),
            "duration_hours": round(sum(e.duration_s for e in group) / 3600, 3),
            "tasks": sorted({e.task for e in group}),
        }

    fps_values = [e.fps for e in readable if e.fps > 0]
    frames_values = [e.frame_count for e in readable]
    duration_values = [e.duration_s for e in readable]
    min_fps = float(cfg["quality"].get("min_fps", 15.0))
    low_fps = [
        {
            "path": str(Path(e.path).relative_to(root)),
            "fps": round(e.fps, 2),
            "frames": e.frame_count,
            "duration_s": round(e.duration_s, 2),
        }
        for e in readable
        if e.fps < min_fps
    ]

    label_audit: list[dict[str, Any]] = []
    for labels_dir, info in sorted(label_files.items(), key=lambda kv: str(kv[0])):
        label_entries = info["entries"]
        task_entries = [e for e in entries if e.task == labels_dir.name]
        present_keys = {
            Path(e.path).relative_to(labels_dir).with_suffix("").as_posix()
            for e in task_entries
            if str(Path(e.path)).startswith(str(labels_dir))
        }
        stale = sorted(set(label_entries) - present_keys)
        missing = sorted(present_keys - set(label_entries))
        label_audit.append(
            {
                "task": labels_dir.name,
                "labels_file": str(info["path"]),
                "label_entries": len(label_entries),
                "mcaps_on_disk": len(task_entries),
                "labels_without_mcap": len(stale),
                "mcaps_without_label": len(missing),
                "label_status_counts": dict(
                    Counter(_label_status(v) or "(none)" for v in label_entries.values())
                ),
                "stale_examples": stale[:10],
                "missing_examples": missing[:10],
            }
        )

    corrupt = [
        {
            "path": str(Path(e.path).relative_to(root)),
            "size_mb": e.size_mb,
            "error": e.error,
            "task": e.task,
        }
        for e in entries
        if e.status != "ok"
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "config": cfg,
        "files": {
            "total": len(entries),
            "readable": len(ok),
            "corrupt": len(entries) - len(ok),
            "with_frames": len(readable),
            "total_size_gb": round(sum(e.size_bytes for e in entries) / 1e9, 2),
            "status_counts": dict(status_counts),
        },
        "frames": {
            "total": sum(frames_values),
            "min": min(frames_values) if frames_values else None,
            "median": _median([float(x) for x in frames_values]),
            "max": max(frames_values) if frames_values else None,
            "total_hours": round(sum(duration_values) / 3600, 2),
            "median_duration_s": _median(duration_values),
            "median_fps": _median(fps_values),
            "min_fps": round(min(fps_values), 2) if fps_values else None,
            "max_fps": round(max(fps_values), 2) if fps_values else None,
        },
        "tasks": by_task,
        "robots": by_robot,
        "hand_vendors": dict(Counter(e.hand_vendor for e in ok if e.hand_vendor)),
        "dates": dict(Counter(e.meta_date for e in ok if e.meta_date)),
        "labels": {
            "status_counts": dict(label_counts),
            "audit": label_audit,
        },
        "anomalies": {
            "corrupt_files": corrupt,
            "low_fps_episodes_count": len(low_fps),
            "low_fps_episodes": low_fps[:20],
            "no_frames_episodes": [
                str(Path(e.path).relative_to(root)) for e in ok if e.frame_count == 0
            ],
            "meta_missing_count": sum(1 for e in ok if not e.meta_ok),
            "goal_missing_count": sum(1 for e in ok if not e.goal),
        },
    }


def index_dataset(
    root: str | Path,
    cfg: dict[str, Any],
    progress: bool = True,
) -> tuple[list[EpisodeEntry], dict[str, Any]]:
    root_path, paths = discover_episode_paths(root, cfg)
    if not paths:
        raise AuditError(
            f"no MCAP files matched {cfg['dataset']['mcap_glob']!r} under {root_path}"
        )
    label_files = load_label_files(root_path, cfg)
    entries: list[EpisodeEntry] = []
    iterator: Any = paths
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(paths, desc="index", unit="episode")
        except Exception:  # noqa: BLE001
            iterator = paths
    for path in iterator:
        entries.append(probe_episode(Path(path), root_path, cfg, label_files))
    entries.sort(key=lambda e: (e.task, e.run, e.episode_id))
    summary = summarize_index(entries, root_path, label_files, cfg)
    return entries, summary
