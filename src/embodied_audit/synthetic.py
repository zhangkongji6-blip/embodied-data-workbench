"""Synthetic G1-style MCAP dataset generator for demos and tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mcap.writer import Writer as MCAPWriter

from .discover import AuditError

BASE_NS = 1_700_000_000_000_000_000


def _render(t: float, frame_index: int, dim: int = 0) -> np.ndarray:
    height, width = 96, 128
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (40 + 20 * dim, 60, 80)
    tile = 12
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            if ((x // tile) + (y // tile)) % 2 == 0:
                img[y : y + tile, x : x + tile] = (190, 190, 190)
    x0 = int(4 + (width - 24) * ((t % 1.5) / 1.5))
    cv2.rectangle(img, (x0, 30), (x0 + 16, 66), (20, 20, 220), -1)
    rng = np.random.default_rng(100 + frame_index + 1000 * dim)
    noise = rng.integers(0, 6, (height, width, 3), dtype=np.uint8)
    return cv2.add(img, noise)


def _jpeg_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise AuditError("failed to encode synthetic JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_meta(task: str, robot: str, date: str) -> dict[str, Any]:
    return {
        "info": {
            "version": "1.0.0",
            "robot": robot,
            "date": date,
            "author": "synthetic",
            "image": {"width": 128, "height": 96, "fps": 30},
            "depth": {"width": 128, "height": 96, "fps": 30},
            "audio": {"sample_rate": 16000, "channels": 1, "format": "PCM", "bits": 16},
            "joint_names": {
                "left_arm": [f"left_j{i}" for i in range(7)],
                "left_ee": [],
                "right_arm": [],
                "right_ee": [],
                "body": [],
            },
        },
        "text": {
            "goal": f"Synthetic task {task}",
            "desc": "task description",
            "steps": "step1: do this; step2: do that",
        },
    }


def _write_episode(
    path: Path,
    meta: dict[str, Any],
    duration_s: float = 2.0,
    fps: float = 30.0,
    blur_color0: bool = False,
    freeze_color3_window: tuple[float, float] | None = None,
    timestamp_gap_window: tuple[float, float] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(duration_s * fps))
    frames: list[tuple[int, bytes]] = []
    previous_color3: str | None = None
    for k in range(n_frames):
        t = k / fps
        ns = BASE_NS + int(round(t * 1e9))
        colors: dict[str, Any] = {}
        for dim, name in enumerate(("color_0", "color_1", "color_2", "color_3")):
            img = _render(t, k, dim)
            if name == "color_0" and blur_color0:
                img = cv2.GaussianBlur(img, (21, 21), 0)
            if (
                name == "color_3"
                and freeze_color3_window is not None
                and freeze_color3_window[0] <= t < freeze_color3_window[1]
                and previous_color3 is not None
            ):
                b64 = previous_color3
            else:
                b64 = _jpeg_b64(img)
                if name == "color_3":
                    previous_color3 = b64
            colors[name] = {
                "encoding": "jpeg",
                "height": img.shape[0],
                "width": img.shape[1],
                "channels": 3,
                "data": b64,
            }
        skip_frame = False
        if timestamp_gap_window is not None:
            lo, hi = timestamp_gap_window
            if lo <= t < hi:
                skip_frame = True
        q = np.array(
            [0.35 * np.sin(2 * np.pi * 0.4 * t + 0.2 * j) for j in range(36)],
            dtype=np.float64,
        )
        hand = np.array([0.05 * np.sin(2 * np.pi * 0.3 * t + 0.1 * j) for j in range(12)])
        ee = np.array([0.1 * np.sin(2 * np.pi * 0.2 * t + 0.1 * j) for j in range(12)])
        frame: dict[str, Any] = {
            "idx": k,
            "sample_time_ns": ns,
            "colors": colors,
            "depths": {},
            "states": {
                "robot_q_current": q.tolist(),
                "hand_state": hand.tolist(),
                "ee_state": ee.tolist(),
            },
            "actions": {
                "robot_q_desired": (q + 0.01).tolist(),
                "hand_cmd": hand.tolist(),
                "ee_state": ee.tolist(),
            },
            "tactiles": None,
            "audios": None,
            "sim_state": None,
        }
        if not skip_frame:
            frames.append((ns, json.dumps(frame).encode("utf-8")))
    with open(path, "wb") as fh:
        writer = MCAPWriter(fh)
        writer.start()
        meta_ch = writer.register_channel(
            topic="/episode/meta", message_encoding="json", schema_id=0
        )
        frame_ch = writer.register_channel(
            topic="/whole_body/frame", message_encoding="json", schema_id=0
        )
        writer.add_message(
            meta_ch,
            log_time=BASE_NS,
            data=json.dumps(meta, ensure_ascii=False).encode("utf-8"),
            publish_time=BASE_NS,
        )
        for ns, data in frames:
            writer.add_message(frame_ch, log_time=ns, data=data, publish_time=ns)
        writer.finish()


def generate_synthetic_g1_dataset(root: str | Path) -> dict[str, Any]:
    """Create a small dataset with one good, one defective and one corrupt episode."""
    root_path = Path(root)
    if root_path.exists():
        raise AuditError(f"output path already exists: {root_path}")
    task_a = root_path / "synthetic_task"
    run_a = task_a / "2026_06_12_robot_10266"
    good_path = run_a / "episode_0000.mcap"
    warn_path = run_a / "episode_0001.mcap"
    _write_episode(good_path, _make_meta("synthetic_task", "10266 inspire", "2026-06-12"))
    _write_episode(
        warn_path,
        _make_meta("synthetic_task", "10266 inspire", "2026-06-12"),
        blur_color0=False,
        freeze_color3_window=(0.3, 0.7),
        timestamp_gap_window=(0.8, 1.8),
    )
    task_b = root_path / "other_task"
    run_b = task_b / "2026_06_12_robot_8525"
    run_b.mkdir(parents=True, exist_ok=True)
    (run_b / "episode_0000.mcap").write_bytes(b"not a valid mcap file")

    labels = {
        "2026_06_12_robot_10266/episode_0000": "unreviewed",
        "2026_06_12_robot_10266/episode_0001": "unreviewed",
        "2026_06_12_robot_10266/episode_0099": "unreviewed",
    }
    (task_a / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "root": str(root_path),
        "episodes": [str(good_path), str(warn_path), str(run_b / "episode_0000.mcap")],
        "stale_labels": 1,
    }
