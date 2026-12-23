from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": {
        "root": "~/wbc_pico_record/data/tasks",
        "mcap_glob": "*/*/*.mcap",
        "labels_filename": "labels.json",
        "meta_topic": "/episode/meta",
        "frame_topic": "/whole_body/frame",
    },
    "quality": {
        "default_blur_threshold": 80.0,
        "camera_blur_thresholds": {
            "color_0": 80.0,
            "color_1": 80.0,
            "color_2": 40.0,
            "color_3": 8.0,
        },
        "brightness_range": [20.0, 235.0],
        "freeze_max_run": 5,
        "max_gap_s": 1.0,
        "min_fps": 15.0,
        "max_joint_speed": 8.0,
        "min_joint_speed_dt_s": 0.002,
        "speed_checked_roles": ["robot_q_current", "hand_state"],
        "min_decode_ok_ratio": 0.99,
        "max_low_blur_ratio": 0.05,
        "max_missing_camera_ratio": 0.02,
        "max_tracking_mae": 0.25,
        "static_motion_threshold": 0.02,
        # Optional per-robot/hand quality overrides, keyed by info.robot.
        # Example: {"10266 inspire": {"camera_blur_thresholds": {"color_2": 38.8}}}
        "robot_profiles": {},
    },
    "tracking_pairs": {
        "robot_q_current": "robot_q_desired",
        "hand_state": "hand_cmd",
        "ee_state": "ee_state",
    },
    "output": {"save_plots": True, "top_worst": 10},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        return copy.deepcopy(DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as fh:
        user_cfg = yaml.safe_load(fh) or {}
    return deep_merge(DEFAULT_CONFIG, user_cfg)
