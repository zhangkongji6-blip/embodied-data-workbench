import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_audit.config import load_config  # noqa: E402
from embodied_audit.lerobot_export import (  # noqa: E402
    export_lerobot_dataset,
    resample_indices,
    select_export_episodes,
)
from embodied_audit.synthetic import generate_synthetic_g1_dataset  # noqa: E402


def test_resample_indices_nearest():
    ts = [int(round(i / 30.0 * 1e9)) for i in range(60)]
    indices = resample_indices(ts, 10.0)
    # 60 raw frames at 30 fps span ~1.97 s -> 20 targets at 10 fps
    assert len(indices) == 20
    assert indices[:5] == [0, 3, 6, 9, 12]
    assert indices[-1] == 57


def test_select_export_episodes_filters_task_robot_and_quality(tmp_path):
    dataset = tmp_path / "g1"
    generate_synthetic_g1_dataset(dataset)
    cfg = load_config(ROOT / "configs" / "g1.yaml")
    entries = select_export_episodes(
        dataset,
        cfg,
        task=["synthetic_task"],
        robot=["10266 inspire"],
        max_episodes=10,
        select="smallest",
    )
    assert {e.episode_id for e in entries} == {"episode_0000", "episode_0001"}

    quality = tmp_path / "quality.jsonl"
    quality.write_text(
        json.dumps(
            {
                "task": "synthetic_task",
                "run": "2026_06_12_robot_10266",
                "episode": "episode_0000",
                "path": str(dataset / "synthetic_task/2026_06_12_robot_10266/episode_0000.mcap"),
                "verdict": "good",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    filtered = select_export_episodes(
        dataset,
        cfg,
        task=["synthetic_task"],
        quality_jsonl=[quality],
        verdicts=["good"],
        max_episodes=10,
    )
    assert [e.episode_id for e in filtered] == ["episode_0000"]


def test_export_lerobot_subset_if_available(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    dataset = tmp_path / "g1"
    generate_synthetic_g1_dataset(dataset)
    cfg = load_config(ROOT / "configs" / "g1.yaml")
    entries = select_export_episodes(
        dataset,
        cfg,
        task=["synthetic_task"],
        robot=["10266 inspire"],
        max_episodes=1,
        select="smallest",
    )
    out = tmp_path / "lerobot"
    info = export_lerobot_dataset(
        entries,
        out,
        "local/g1_synthetic_test",
        fps=5,
        image_width=64,
        image_height=48,
        validate=True,
        progress=False,
    )
    assert info["episodes_exported"] == 1
    assert info["episodes_failed"] == 0
    assert info["frames_exported"] > 0
    assert info["validation"]["loaded"] is True
    assert info["validation"]["length"] == info["frames_exported"]
    assert (out / "meta" / "info.json").is_file()
    assert (out / "data").is_dir()
    assert (out / "videos").is_dir()
    assert np.isclose(info["fps"], 5.0)
