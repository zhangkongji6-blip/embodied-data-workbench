import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_audit.audit import audit_episode, audit_episodes, summarize_audit  # noqa: E402
from embodied_audit.config import load_config  # noqa: E402
from embodied_audit.discover import (  # noqa: E402
    discover_episode_paths,
    index_dataset,
    load_label_files,
    probe_episode,
)
from embodied_audit.report import (  # noqa: E402
    write_audit_outputs,
    write_index_outputs,
)
from embodied_audit.synthetic import generate_synthetic_g1_dataset  # noqa: E402


def test_index_and_audit_synthetic_dataset(tmp_path):
    dataset = tmp_path / "g1"
    generate_synthetic_g1_dataset(dataset)
    cfg = load_config(ROOT / "configs" / "g1.yaml")
    cfg["dataset"]["root"] = str(dataset)

    entries, summary = index_dataset(dataset, cfg, progress=False)
    assert summary["files"]["total"] == 3
    assert summary["files"]["readable"] == 2
    assert summary["files"]["corrupt"] == 1
    assert summary["frames"]["total"] == 90  # 60 + 30 (gap drops 30 frames)
    assert len(summary["labels"]["audit"]) == 1
    label_audit = summary["labels"]["audit"][0]
    assert label_audit["labels_without_mcap"] == 1
    assert label_audit["mcaps_without_label"] == 0
    assert summary["robots"]["10266 inspire"]["files"] == 2

    index_out = tmp_path / "index"
    write_index_outputs(entries, summary, index_out, cfg)
    assert (index_out / "episodes.csv").is_file()
    assert (index_out / "episodes.jsonl").is_file()
    assert (index_out / "summary.json").is_file()
    assert (index_out / "report.md").is_file()
    assert (index_out / "episodes_by_task.png").is_file()

    root_path, paths = discover_episode_paths(dataset, cfg)
    label_files = load_label_files(root_path, cfg)
    selected = [
        probe_episode(p, root_path, cfg, label_files)
        for p in paths
        if p.name in {"episode_0000.mcap", "episode_0001.mcap"}
        and "synthetic_task" in str(p)
    ]
    results = audit_episodes(selected, cfg, progress=False)
    by_name = {r["episode"]: r for r in results}
    good = by_name["episode_0000"]
    assert good["verdict"] == "good"
    assert good["tracking"]["robot_q_current->robot_q_desired"]["mae"] > 0
    warn = by_name["episode_0001"]
    assert warn["verdict"] == "warn"
    assert "frozen:color_3" in warn["flags"]
    assert "timestamp_gap" in warn["flags"]

    audit_summary = summarize_audit(results, cfg)
    assert audit_summary["episodes_audited"] == 2
    assert audit_summary["verdicts"] == {"good": 1, "warn": 1, "bad": 0}
    audit_out = tmp_path / "audit"
    write_audit_outputs(results, audit_summary, audit_out, cfg, scope_note="test")
    assert (audit_out / "quality.jsonl").is_file()
    assert (audit_out / "quality.csv").is_file()
    assert (audit_out / "report.md").is_file()
    assert (audit_out / "audit_overview.png").is_file()
    saved = json.loads((audit_out / "summary.json").read_text(encoding="utf-8"))
    assert saved["verdicts"]["warn"] == 1


def test_frame_stride_and_robot_profile(tmp_path):
    dataset = tmp_path / "g1"
    generate_synthetic_g1_dataset(dataset)
    cfg = load_config(ROOT / "configs" / "g1.yaml")
    root_path, paths = discover_episode_paths(dataset, cfg)
    label_files = load_label_files(root_path, cfg)
    good_path = [p for p in paths if p.name == "episode_0000.mcap" and "synthetic_task" in str(p)][0]
    entry = probe_episode(good_path, root_path, cfg, label_files)

    strided = audit_episode(entry, cfg, frame_stride=2)
    assert strided["source_frames"] == 60
    assert strided["frames"] == 30
    assert strided["frame_stride"] == 2
    assert strided["verdict"] == "good"

    # A robot profile override must be merged into the audit thresholds.
    cfg["quality"]["robot_profiles"]["10266 inspire"] = {
        "camera_blur_thresholds": {"color_0": 1_000_000.0}
    }
    profiled = audit_episode(entry, cfg)
    assert "blur:color_0" in profiled["flags"]
    assert profiled["cameras"]["color_0"]["threshold"] == 1_000_000.0


def test_cli_synthetic_index_audit(tmp_path):
    from embodied_audit.cli import main

    dataset = tmp_path / "g1"
    assert main(["synthetic", str(dataset)]) == 0
    index_out = tmp_path / "index"
    audit_out = tmp_path / "audit"
    assert (
        main(
            [
                "index",
                str(dataset),
                "--config",
                str(ROOT / "configs" / "g1.yaml"),
                "--out",
                str(index_out),
                "--no-progress",
            ]
        )
        == 0
    )
    assert (index_out / "summary.json").is_file()
    assert (
        main(
            [
                "audit",
                str(dataset),
                "--config",
                str(ROOT / "configs" / "g1.yaml"),
                "--out",
                str(audit_out),
                "--limit",
                "2",
                "--select",
                "first",
                "--robot",
                "10266 inspire",
                "--no-progress",
            ]
        )
        == 0
    )
    summary = json.loads((audit_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["episodes_audited"] == 2
