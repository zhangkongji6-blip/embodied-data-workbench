"""Frame-level quality audit for G1 ``/whole_body/frame`` MCAP recordings."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mcap.reader import make_reader

from .config import deep_merge
from .discover import EpisodeEntry


def _decode_image(item: Any) -> np.ndarray | None:
    if not isinstance(item, dict):
        return None
    payload = item.get("data")
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    elif isinstance(payload, str):
        if not payload:
            return None
        if payload.startswith("data:") and "," in payload:
            payload = payload.split(",", 1)[1]
        try:
            raw = base64.b64decode(payload)
        except Exception:  # noqa: BLE001 - malformed image payload
            return None
    else:
        return None
    if not raw:
        return None
    try:
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return img


def _image_hash(gray: np.ndarray) -> str:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return hashlib.md5(small.tobytes()).hexdigest()


def _numeric_vector(value: Any) -> np.ndarray | None:
    if not isinstance(value, (list, tuple)) or not value:
        return None
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
    return np.asarray(value, dtype=np.float64)


def _finite_stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": None, "min": None, "p05": None, "median": None, "count": 0}
    return {
        "mean": round(float(arr.mean()), 4),
        "min": round(float(arr.min()), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "median": round(float(np.median(arr)), 4),
        "count": int(arr.size),
    }


def _freeze_count(hashes: list[str], ok: list[bool], max_run: int) -> int:
    frozen = 0
    run = 0
    prev: str | None = None
    for h, good in zip(hashes, ok):
        if not good or not h:
            run = 0
            prev = None
            continue
        if h == prev:
            run += 1
        else:
            prev = h
            run = 1
        if run > max_run:
            frozen += 1
    return frozen


def audit_episode(
    entry: EpisodeEntry, cfg: dict[str, Any], frame_stride: int = 1
) -> dict[str, Any]:
    frame_stride = max(1, int(frame_stride))
    q = cfg["quality"]
    profiles = q.get("robot_profiles", {}) or {}
    if entry.robot and isinstance(profiles, dict) and entry.robot in profiles:
        q = deep_merge(q, profiles[entry.robot])
    frame_topic = cfg["dataset"]["frame_topic"]
    max_gap_ns = int(round(float(q["max_gap_s"]) * 1e9))
    min_dt_s = float(q["min_joint_speed_dt_s"])
    result: dict[str, Any] = {
        "task": entry.task,
        "run": entry.run,
        "episode": entry.episode_id,
        "path": entry.path,
        "size_mb": entry.size_mb,
        "label_status": entry.label_status,
        "robot": entry.robot,
        "hand_vendor": entry.hand_vendor,
        "meta_date": entry.meta_date,
        "goal": entry.goal,
        "frame_stride": frame_stride,
        "source_frames": entry.frame_count,
        "status": "ok",
        "verdict": "bad",
        "bad_reasons": [],
        "warn_reasons": [],
        "flags": [],
    }

    frame_ts: list[int] = []
    frame_idx: list[int | None] = []
    camera_data: dict[str, dict[str, list[Any]]] = {}
    state_series: dict[str, dict[int, np.ndarray]] = {}
    action_series: dict[str, dict[int, np.ndarray]] = {}
    frame_counter = 0

    try:
        with open(entry.path, "rb") as fh:
            reader = make_reader(fh)
            raw_index = -1
            for _schema, channel, message in reader.iter_messages(topics=frame_topic):
                raw_index += 1
                if frame_stride > 1 and raw_index % frame_stride != 0:
                    continue
                try:
                    data = json.loads(message.data)
                except Exception:  # noqa: BLE001
                    continue
                ts = data.get("sample_time_ns")
                if not isinstance(ts, (int, float)) or isinstance(ts, bool):
                    ts = message.log_time
                ts_ns = int(ts)
                frame_ts.append(ts_ns)
                idx = data.get("idx")
                frame_idx.append(idx if isinstance(idx, int) else None)

                colors = data.get("colors")
                if isinstance(colors, dict):
                    for name, item in colors.items():
                        cam = camera_data.setdefault(
                            name,
                            {
                                "ts": [],
                                "blur": [],
                                "brightness": [],
                                "hashes": [],
                                "decode_ok": [],
                            },
                        )
                        img = _decode_image(item)
                        cam["ts"].append(ts_ns)
                        if img is None:
                            cam["decode_ok"].append(False)
                            cam["blur"].append(float("nan"))
                            cam["brightness"].append(float("nan"))
                            cam["hashes"].append("")
                            continue
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        cam["decode_ok"].append(True)
                        cam["blur"].append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                        cam["brightness"].append(float(gray.mean()))
                        cam["hashes"].append(_image_hash(gray))

                states = data.get("states")
                if isinstance(states, dict):
                    for role, value in states.items():
                        vec = _numeric_vector(value)
                        if vec is not None:
                            state_series.setdefault(role, {})[frame_counter] = vec
                actions = data.get("actions")
                if isinstance(actions, dict):
                    for role, value in actions.items():
                        vec = _numeric_vector(value)
                        if vec is not None:
                            action_series.setdefault(role, {})[frame_counter] = vec
                frame_counter += 1
    except Exception as exc:  # noqa: BLE001 - keep corrupt episode in the report
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]
        result["bad_reasons"] = ["load_error"]
        result["flags"] = ["load_error"]
        return result

    n_frames = len(frame_ts)
    result["frames"] = n_frames
    if n_frames == 0:
        result["bad_reasons"] = ["no_frames"]
        result["flags"] = ["no_frames"]
        return result

    ts_arr = np.asarray(frame_ts, dtype=np.int64)
    duration_s = max(0.0, (int(ts_arr[-1]) - int(ts_arr[0])) / 1e9)
    diffs_ns = np.diff(ts_arr)
    diffs = diffs_ns / 1e9
    fps_source = entry.frame_count if entry.frame_count > 0 else n_frames
    fps = fps_source / duration_s if duration_s > 0 else 0.0
    monotonic_violations = int(np.sum(diffs_ns < 0))
    duplicate_intervals = int(np.sum(diffs_ns == 0))
    gap_idx = np.nonzero(diffs_ns > max_gap_ns)[0]
    gaps = [
        {
            "start_s": round(float((ts_arr[i] - ts_arr[0]) / 1e9), 3),
            "duration_s": round(float(diffs[i]), 3),
        }
        for i in gap_idx[:10]
    ]
    max_gap_s = float(diffs.max()) if len(diffs) else 0.0
    idx_present = [i for i in frame_idx if isinstance(i, int)]
    idx_breaks = 0
    if frame_stride == 1 and len(idx_present) == n_frames and n_frames > 1:
        idx_breaks = int(np.sum(np.diff(np.asarray(idx_present)) != 1))

    result["duration_s"] = round(duration_s, 3)
    result["fps"] = round(fps, 2)
    result["idx_breaks"] = idx_breaks
    result["timestamps"] = {
        "monotonic_violations": monotonic_violations,
        "duplicate_intervals": duplicate_intervals,
        "gaps_count": int(len(gap_idx)),
        "max_gap_s": round(max_gap_s, 3),
        "gaps": gaps,
    }

    # ---------- cameras ----------
    camera_stats: dict[str, Any] = {}
    thresholds = q.get("camera_blur_thresholds", {}) or {}
    default_threshold = float(q.get("default_blur_threshold", 80.0))
    lo, hi = q["brightness_range"]
    bad_reasons: list[str] = []
    warn_reasons: list[str] = []

    if fps < float(q["min_fps"]):
        warn_reasons.append("low_fps")
    if monotonic_violations > 0:
        bad_reasons.append("timestamp_non_monotonic")
    if frame_stride == 1 and len(gap_idx) > 0:
        warn_reasons.append("timestamp_gap")

    for name in sorted(camera_data):
        cam = camera_data[name]
        blur = np.asarray(cam["blur"], dtype=float)
        brightness = np.asarray(cam["brightness"], dtype=float)
        ok = np.asarray(cam["decode_ok"], dtype=bool)
        threshold = float(thresholds.get(name, default_threshold))
        low_blur = int(np.sum(ok & (blur < threshold)))
        low_blur_ratio = low_blur / len(ok) if len(ok) else 0.0
        decode_failures = int(np.sum(~ok))
        decode_ratio = 1.0 - (decode_failures / len(ok) if len(ok) else 1.0)
        out_of_range = int(np.sum(ok & ((brightness < lo) | (brightness > hi))))
        frozen = _freeze_count(cam["hashes"], cam["decode_ok"], int(q["freeze_max_run"]))
        missing = max(0, n_frames - len(cam["ts"]))
        missing_ratio = missing / n_frames if n_frames else 0.0
        camera_stats[name] = {
            "count": len(cam["ts"]),
            "threshold": threshold,
            "decode_failures": decode_failures,
            "blur": _finite_stats(cam["blur"]),
            "low_blur_frames": low_blur,
            "low_blur_ratio": round(low_blur_ratio, 4),
            "brightness": _finite_stats(cam["brightness"]),
            "out_of_range_frames": out_of_range,
            "frozen_frames": frozen,
            "missing_frames": missing,
            "missing_ratio": round(missing_ratio, 4),
        }
        if decode_ratio < float(q["min_decode_ok_ratio"]):
            bad_reasons.append(f"decode_fail:{name}")
        if low_blur_ratio > float(q["max_low_blur_ratio"]):
            warn_reasons.append(f"blur:{name}")
        if out_of_range > 0:
            warn_reasons.append(f"brightness:{name}")
        if frozen > 0:
            warn_reasons.append(f"frozen:{name}")
        if missing_ratio > float(q["max_missing_camera_ratio"]):
            warn_reasons.append(f"missing_camera:{name}")
    result["cameras"] = camera_stats

    # ---------- states / actions ----------
    def _role_stats(series: dict[str, dict[int, np.ndarray]], with_speed: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for role in sorted(series):
            frames = sorted(series[role])
            vectors = [series[role][i] for i in frames]
            dims = len(vectors[0]) if vectors else 0
            invalid = 0
            for vec in vectors:
                if len(vec) != dims or not np.all(np.isfinite(vec)):
                    invalid += 1
            stats: dict[str, Any] = {
                "count": len(frames),
                "dims": dims,
                "invalid_frames": invalid,
            }
            if with_speed and vectors:
                max_speed = 0.0
                min_vals = np.min(np.vstack(vectors), axis=0)
                max_vals = np.max(np.vstack(vectors), axis=0)
                stats["motion_excursion"] = round(float(np.max(max_vals - min_vals)), 4)
                prev_i: int | None = None
                prev_vec: np.ndarray | None = None
                for fi in frames:
                    vec = series[role][fi]
                    if prev_i is not None and prev_vec is not None and len(vec) == len(prev_vec):
                        dt = (int(ts_arr[fi]) - int(ts_arr[prev_i])) / 1e9
                        if dt > min_dt_s:
                            speed = float(np.max(np.abs(vec - prev_vec)) / dt)
                            max_speed = max(max_speed, speed)
                    prev_i = fi
                    prev_vec = vec
                stats["max_speed"] = round(max_speed, 4)
            out[role] = stats
        return out

    state_stats = _role_stats(state_series, with_speed=True)
    action_stats = _role_stats(action_series, with_speed=False)
    result["states"] = state_stats
    result["actions"] = action_stats

    for role, stats in state_stats.items():
        if stats["invalid_frames"] > 0:
            bad_reasons.append(f"state_invalid:{role}")
        if (
            role in (q.get("speed_checked_roles") or ["robot_q_current", "hand_state"])
            and stats.get("max_speed", 0.0) > float(q["max_joint_speed"])
        ):
            warn_reasons.append(f"joint_speed:{role}")
    for role, stats in action_stats.items():
        if stats["invalid_frames"] > 0:
            bad_reasons.append(f"action_invalid:{role}")

    static_threshold = float(q["static_motion_threshold"])
    motion_roles = [r for r in ("robot_q_current", "hand_state") if r in state_stats]
    if motion_roles and all(
        state_stats[r].get("motion_excursion", 0.0) < static_threshold
        for r in motion_roles
    ):
        bad_reasons.append("static_episode")

    # ---------- state/action tracking error ----------
    tracking: dict[str, Any] = {}
    pairs = cfg.get("tracking_pairs", {}) or {}
    for state_role, action_role in pairs.items():
        s_series = state_series.get(state_role)
        a_series = action_series.get(action_role)
        if not s_series or not a_series:
            continue
        common = sorted(set(s_series) & set(a_series))
        errors: list[np.ndarray] = []
        mismatched_dims = 0
        for fi in common:
            a = s_series[fi]
            b = a_series[fi]
            if a.shape != b.shape:
                mismatched_dims += 1
                continue
            errors.append(np.abs(a - b))
        if not errors:
            continue
        arr = np.vstack(errors)
        per_frame = arr.mean(axis=1)
        per_dim = arr.mean(axis=0)
        worst_dim = int(np.argmax(per_dim))
        metric = {
            "state_role": state_role,
            "action_role": action_role,
            "frames": len(errors),
            "mae": round(float(arr.mean()), 5),
            "max_abs_error": round(float(arr.max()), 5),
            "max_frame_mae": round(float(per_frame.max()), 5),
            "worst_dim": worst_dim,
            "worst_dim_mae": round(float(per_dim[worst_dim]), 5),
            "mismatched_dim_frames": mismatched_dims,
        }
        tracking[f"{state_role}->{action_role}"] = metric
        if float(arr.mean()) > float(q["max_tracking_mae"]):
            warn_reasons.append(f"tracking_mae:{state_role}")
    result["tracking"] = tracking

    result["bad_reasons"] = sorted(set(bad_reasons))
    result["warn_reasons"] = sorted(set(warn_reasons))
    result["flags"] = sorted(set(bad_reasons) | set(warn_reasons))
    if bad_reasons:
        result["verdict"] = "bad"
    elif warn_reasons:
        result["verdict"] = "warn"
    else:
        result["verdict"] = "good"
    return result


def summarize_audit(results: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    verdicts = Counter(r["verdict"] for r in results)
    flag_counts = Counter(flag for r in results for flag in r.get("flags", []))
    bad_reason_counts = Counter(reason for r in results for reason in r.get("bad_reasons", []))
    warn_reason_counts = Counter(reason for r in results for reason in r.get("warn_reasons", []))

    def _by(key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for value in sorted({str(r.get(key)) for r in results}):
            group = [r for r in results if str(r.get(key)) == value]
            out[value] = {
                "episodes": len(group),
                "good": sum(1 for r in group if r["verdict"] == "good"),
                "warn": sum(1 for r in group if r["verdict"] == "warn"),
                "bad": sum(1 for r in group if r["verdict"] == "bad"),
                "frames": sum(int(r.get("frames", 0)) for r in group),
            }
        return out

    tracking_values: dict[str, list[float]] = {}
    for r in results:
        for pair, metric in (r.get("tracking") or {}).items():
            tracking_values.setdefault(pair, []).append(float(metric["mae"]))
    tracking_summary = {
        pair: {
            "episodes": len(values),
            "mean_mae": round(float(np.mean(values)), 5),
            "median_mae": round(float(np.median(values)), 5),
            "max_mae": round(float(np.max(values)), 5),
        }
        for pair, values in tracking_values.items()
    }

    worst = sorted(
        [r for r in results if r.get("verdict") != "good"],
        key=lambda r: (
            0 if r.get("verdict") == "bad" else 1,
            -len(r.get("flags", [])),
            r.get("task", ""),
        ),
    )[: int(cfg.get("output", {}).get("top_worst", 10))]

    return {
        "episodes_audited": len(results),
        "verdicts": {
            "good": verdicts.get("good", 0),
            "warn": verdicts.get("warn", 0),
            "bad": verdicts.get("bad", 0),
        },
        "pass_rate": round(verdicts.get("good", 0) / len(results), 4) if results else 0.0,
        "flag_counts": dict(sorted(flag_counts.items())),
        "bad_reason_counts": dict(sorted(bad_reason_counts.items())),
        "warn_reason_counts": dict(sorted(warn_reason_counts.items())),
        "by_task": _by("task"),
        "by_robot": _by("robot"),
        "tracking": tracking_summary,
        "worst_episodes": [
            {
                "task": r.get("task"),
                "run": r.get("run"),
                "episode": r.get("episode"),
                "verdict": r.get("verdict"),
                "flags": r.get("flags"),
                "frames": r.get("frames"),
                "fps": r.get("fps"),
            }
            for r in worst
        ],
    }


def audit_episodes(
    entries: list[EpisodeEntry],
    cfg: dict[str, Any],
    progress: bool = True,
    frame_stride: int = 1,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    iterator: Any = entries
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(entries, desc="audit", unit="episode")
        except Exception:  # noqa: BLE001
            iterator = entries
    for entry in iterator:
        results.append(audit_episode(entry, cfg, frame_stride=frame_stride))
    return results
