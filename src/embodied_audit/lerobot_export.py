"""Export filtered G1 episodes to a LeRobot v3.0 dataset.

Requires the optional ``lerobot[dataset]`` dependency (see pyproject ``export`` extra).
The exporter maps one G1 ``/whole_body/frame`` stream to:

* 4 RGB video features: ``observation.images.color_0..3``
* ``observation.state`` = ``robot_q_current`` (36) + ``hand_state`` (12) = 48-D
* ``action`` = ``robot_q_desired`` (36) + ``hand_cmd`` (12) = 48-D

Frames are resampled from the raw ~30 fps stream to a target fps (default 10)
by nearest timestamp, and images are resized (default 320x240) to keep the
first CPU-friendly subset small.
"""

from __future__ import annotations

import base64
import json
import math
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from mcap.reader import make_reader

from .discover import (
    AuditError,
    EpisodeEntry,
    discover_episode_paths,
    load_label_files,
    probe_episode,
)

DEFAULT_CAMERA_KEYS = ("color_0", "color_1", "color_2", "color_3")
STATE_PARTS = (("robot_q_current", 36), ("hand_state", 12))
ACTION_PARTS = (("robot_q_desired", 36), ("hand_cmd", 12))
STATE_NAMES = [f"robot_q_current_{i}" for i in range(36)] + [
    f"hand_state_{i}" for i in range(12)
]
ACTION_NAMES = [f"robot_q_desired_{i}" for i in range(36)] + [
    f"hand_cmd_{i}" for i in range(12)
]


def load_quality_verdicts(
    paths: Iterable[str | Path], verdicts: Iterable[str] = ("good",)
) -> tuple[set[str], set[tuple[str | None, str | None, str | None]]]:
    wanted = set(verdicts)
    allowed_paths: set[str] = set()
    allowed_keys: set[tuple[str | None, str | None, str | None]] = set()
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise AuditError(f"quality file not found: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("verdict") in wanted:
                if row.get("path"):
                    allowed_paths.add(str(row["path"]))
                allowed_keys.add((row.get("task"), row.get("run"), row.get("episode")))
    return allowed_paths, allowed_keys


def select_export_episodes(
    root: str | Path,
    cfg: dict[str, Any],
    *,
    task: Iterable[str] | None = None,
    robot: Iterable[str] | None = None,
    quality_jsonl: Iterable[str | Path] | None = None,
    verdicts: Iterable[str] = ("good",),
    max_episodes: int | None = 8,
    select: str = "smallest",
) -> list[EpisodeEntry]:
    root_path, paths = discover_episode_paths(root, cfg)
    if task:
        tasks = set(task)
        paths = [p for p in paths if p.relative_to(root_path).parts[0] in tasks]
    if not paths:
        raise AuditError("no episodes matched task filter")
    label_files = load_label_files(root_path, cfg)
    entries = [probe_episode(p, root_path, cfg, label_files) for p in paths]
    entries = [e for e in entries if e.status == "ok" and e.frame_count > 0]
    if robot:
        wanted = set(robot)
        entries = [e for e in entries if (e.robot or "") in wanted]
    allowed_paths: set[str] = set()
    allowed_keys: set[tuple[str | None, str | None, str | None]] = set()
    if quality_jsonl:
        allowed_paths, allowed_keys = load_quality_verdicts(quality_jsonl, verdicts)
        entries = [
            e
            for e in entries
            if e.path in allowed_paths
            or (e.task, e.run, e.episode_id) in allowed_keys
        ]
    if not entries:
        raise AuditError("no episodes matched the selection filters")
    if select == "smallest":
        entries.sort(key=lambda e: e.size_bytes)
    elif select == "largest":
        entries.sort(key=lambda e: e.size_bytes, reverse=True)
    else:
        entries.sort(key=lambda e: (e.task, e.run, e.episode_id))
    if max_episodes:
        entries = entries[: int(max_episodes)]
    return entries


def resample_indices(ts_ns: list[int], fps: float) -> list[int]:
    """Return nearest raw frame index for each target timestamp at ``fps``."""
    if fps <= 0:
        raise AuditError("fps must be positive")
    if not ts_ns:
        return []
    start = ts_ns[0]
    duration_s = max(0.0, (ts_ns[-1] - start) / 1e9)
    n_targets = int(math.floor(duration_s * fps)) + 1
    indices: list[int] = []
    for k in range(max(1, n_targets)):
        target = start + int(round(k * 1e9 / fps))
        pos = bisect_left(ts_ns, target)
        if pos <= 0:
            idx = 0
        elif pos >= len(ts_ns):
            idx = len(ts_ns) - 1
        elif ts_ns[pos] - target < target - ts_ns[pos - 1]:
            idx = pos
        else:
            idx = pos - 1
        indices.append(idx)
    return indices


def _decode_color(item: Any, width: int, height: int) -> np.ndarray | None:
    if not isinstance(item, dict):
        return None
    payload = item.get("data")
    if not isinstance(payload, str) or not payload:
        return None
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload)
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return None
    try:
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if img is None:
        return None
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _frame_state_action(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    states = data.get("states") or {}
    actions = data.get("actions") or {}
    try:
        state = np.concatenate(
            [np.asarray(states[name], dtype=np.float64) for name, _dim in STATE_PARTS]
        )
        action = np.concatenate(
            [np.asarray(actions[name], dtype=np.float64) for name, _dim in ACTION_PARTS]
        )
    except KeyError as exc:
        raise AuditError(f"missing state/action field: {exc}") from exc
    if state.shape != (48,) or action.shape != (48,):
        raise AuditError(
            f"unexpected state/action shapes: state={state.shape}, action={action.shape}"
        )
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(action)):
        raise AuditError("non-finite state/action in frame")
    return state.astype(np.float32), action.astype(np.float32)


def _feature_spec(image_width: int, image_height: int, camera_keys: Iterable[str]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for cam in camera_keys:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (image_height, image_width, 3),
            "names": ["height", "width", "channels"],
        }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": (48,),
        "names": STATE_NAMES,
    }
    features["action"] = {
        "dtype": "float32",
        "shape": (48,),
        "names": ACTION_NAMES,
    }
    return features


def export_lerobot_dataset(
    entries: list[EpisodeEntry],
    out_dir: str | Path,
    repo_id: str,
    *,
    frame_topic: str = "/whole_body/frame",
    fps: int = 10,
    image_width: int = 320,
    image_height: int = 240,
    camera_keys: Iterable[str] = DEFAULT_CAMERA_KEYS,
    task_text: str | None = None,
    validate: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except Exception as exc:  # noqa: BLE001
        raise AuditError(
            "LeRobot is required for export. Install with "
            "`pip install 'lerobot[dataset]==0.7.1'` (use the export extra)."
        ) from exc

    out = Path(out_dir).expanduser()
    if out.exists():
        raise AuditError(f"output dataset directory already exists: {out}")
    camera_keys = tuple(camera_keys)
    features = _feature_spec(image_width, image_height, camera_keys)
    robot_type = entries[0].robot if entries else None
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=int(fps),
        features=features,
        root=out,
        robot_type=robot_type,
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=0,
    )

    exported: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    total_frames = 0
    for e in entries:
        if progress:
            print(f"[export] {e.task}/{e.run}/{e.episode_id} ({e.size_mb} MB)")
        try:
            ts: list[int] = []
            with open(e.path, "rb") as fh:
                for _schema, _channel, message in make_reader(fh).iter_messages(
                    topics=frame_topic
                ):
                    try:
                        data = json.loads(message.data)
                    except Exception:  # noqa: BLE001
                        continue
                    value = data.get("sample_time_ns")
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        value = message.log_time
                    ts.append(int(value))
            indices = resample_indices(ts, float(fps))
            if not indices:
                raise AuditError("no frames to export")
            goal = task_text or e.goal or e.task
            needed = Counter(indices)
            added = 0
            with open(e.path, "rb") as fh:
                raw_index = -1
                for _schema, _channel, message in make_reader(fh).iter_messages(
                    topics=frame_topic
                ):
                    raw_index += 1
                    mult = needed.get(raw_index, 0)
                    if mult <= 0:
                        continue
                    data = json.loads(message.data)
                    colors = data.get("colors") or {}
                    rgb_frames: dict[str, np.ndarray] = {}
                    for cam in camera_keys:
                        rgb = _decode_color(colors.get(cam), image_width, image_height)
                        if rgb is None:
                            raise AuditError(
                                f"missing/undecodable camera {cam} in frame {raw_index}"
                            )
                        rgb_frames[f"observation.images.{cam}"] = rgb
                    state, action = _frame_state_action(data)
                    for _ in range(mult):
                        frame = {
                            **rgb_frames,
                            "observation.state": state.copy(),
                            "action": action.copy(),
                            "task": goal,
                        }
                        ds.add_frame(frame)
                        added += 1
            # Sequential encoding avoids POSIX semaphore/process-pool needs in
            # restricted containers and is plenty for small subsets.
            ds.save_episode(parallel_encoding=False)
            exported.append(
                {
                    "task": e.task,
                    "run": e.run,
                    "episode": e.episode_id,
                    "source_path": e.path,
                    "robot": e.robot,
                    "source_frames": e.frame_count,
                    "exported_frames": added,
                }
            )
            total_frames += added
        except Exception as exc:  # noqa: BLE001 - skip bad episode, keep dataset
            failed.append(
                {"task": e.task, "run": e.run, "episode": e.episode_id, "error": str(exc)[:300]}
            )
            try:
                if ds.has_pending_frames():
                    ds.clear_episode_buffer(delete_images=True)
            except Exception:  # noqa: BLE001
                pass
        if progress:
            print(
                f"  frames={exported[-1]['exported_frames'] if exported and exported[-1]['run'] == e.run and exported[-1]['episode'] == e.episode_id else 0}"
            )
    ds.finalize()

    info: dict[str, Any] = {
        "repo_id": repo_id,
        "root": str(out),
        "fps": int(fps),
        "image_width": image_width,
        "image_height": image_height,
        "camera_keys": list(camera_keys),
        "robot_type": robot_type,
        "episodes_requested": len(entries),
        "episodes_exported": len(exported),
        "episodes_failed": len(failed),
        "frames_exported": total_frames,
        "features": features,
        "exported_episodes": exported,
        "failed_episodes": failed,
    }
    if validate:
        try:
            ds_read = LeRobotDataset(repo_id=repo_id, root=out, video_backend="pyav")
            sample = ds_read[0]
            info["validation"] = {
                "loaded": True,
                "length": len(ds_read),
                "features": list(ds_read.features),
                "sample_shapes": {
                    k: list(v.shape)
                    for k, v in sample.items()
                    if hasattr(v, "shape")
                },
            }
        except Exception as exc:  # noqa: BLE001
            info["validation"] = {"loaded": False, "error": str(exc)[:300]}
    return info
