"""CLI: ``python3 -m embodied_audit index|audit``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .audit import audit_episodes, summarize_audit
from .config import load_config
from .discover import (
    AuditError,
    discover_episode_paths,
    index_dataset,
    load_label_files,
    probe_episode,
)
from .report import write_audit_outputs, write_index_outputs
from .synthetic import generate_synthetic_g1_dataset


def _root(root_arg: str | None, cfg: dict) -> Path:
    raw = root_arg or cfg["dataset"]["root"]
    return Path(raw).expanduser()


def _cmd_index(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    root = _root(args.root, cfg)
    entries, summary = index_dataset(root, cfg, progress=not args.no_progress)
    write_index_outputs(entries, summary, args.out, cfg)
    f = summary["files"]
    fr = summary["frames"]
    print(
        f"Indexed {f['total']} episodes: {f['readable']} readable, "
        f"{f['corrupt']} corrupt; {fr['total']:,} frames / {fr['total_hours']} h"
    )
    print(f"Output: {args.out}/ (report.md, summary.json, episodes.csv, episodes.jsonl)")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    root = _root(args.root, cfg)
    root_path, paths = discover_episode_paths(root, cfg)
    if args.task:
        wanted = set(args.task)
        paths = [p for p in paths if p.relative_to(root_path).parts[0] in wanted]
    if not paths:
        raise AuditError("no episodes matched the task filter")
    label_files = load_label_files(root_path, cfg)
    if args.robot:
        wanted_robots = set(args.robot)
        entries = [
            probe_episode(p, root_path, cfg, label_files) for p in paths
        ]
        entries = [e for e in entries if (e.robot or "") in wanted_robots]
        if not entries:
            raise AuditError("no episodes matched the robot filter")
        if args.select == "smallest":
            entries.sort(key=lambda e: e.size_bytes)
        elif args.select == "largest":
            entries.sort(key=lambda e: e.size_bytes, reverse=True)
        if not args.all:
            entries = entries[: args.limit]
    else:
        if args.select == "smallest":
            paths.sort(key=lambda p: p.stat().st_size)
        elif args.select == "largest":
            paths.sort(key=lambda p: p.stat().st_size, reverse=True)
        if not args.all:
            paths = paths[: args.limit]
        entries = [
            probe_episode(p, root_path, cfg, label_files) for p in paths
        ]
    results = audit_episodes(
        entries,
        cfg,
        progress=not args.no_progress,
        frame_stride=args.frame_stride,
    )
    summary = summarize_audit(results, cfg)
    scope = (
        f"{len(results)} episodes selected by {args.select}"
        + (f", tasks={sorted(args.task)}" if args.task else ", all tasks")
        + (f", robots={sorted(args.robot)}" if args.robot else "")
        + (
            f", frame_stride={args.frame_stride}"
            if args.frame_stride > 1
            else ""
        )
    )
    write_audit_outputs(results, summary, args.out, cfg, scope_note=scope)
    v = summary["verdicts"]
    print(
        f"Audited {summary['episodes_audited']} episodes: good {v['good']}, "
        f"warn {v['warn']}, bad {v['bad']}"
    )
    if summary["flag_counts"]:
        print("Flags: " + ", ".join(f"{k}={n}" for k, n in summary["flag_counts"].items()))
    print(f"Output: {args.out}/ (report.md, summary.json, quality.csv, quality.jsonl)")
    return 0


def _cmd_synthetic(args: argparse.Namespace) -> int:
    info = generate_synthetic_g1_dataset(args.out)
    print(f"Wrote synthetic G1 dataset: {info['root']}")
    print("Episodes:")
    for path in info["episodes"]:
        print(f"  {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodied-audit",
        description="Unitree G1 teleoperation dataset index and quality audit",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="fast metadata/label index of all episodes")
    p_index.add_argument("root", nargs="?", default=None, help="dataset root (default: config)")
    p_index.add_argument("--config", default=None)
    p_index.add_argument("--out", default="runs/g1_index")
    p_index.add_argument("--no-progress", action="store_true")
    p_index.set_defaults(func=_cmd_index)

    p_audit = sub.add_parser("audit", help="frame-level quality audit of selected episodes")
    p_audit.add_argument("root", nargs="?", default=None, help="dataset root (default: config)")
    p_audit.add_argument("--config", default=None)
    p_audit.add_argument("--out", default="runs/g1_audit")
    p_audit.add_argument("--limit", type=int, default=20)
    p_audit.add_argument("--all", action="store_true", help="audit all matched episodes")
    p_audit.add_argument("--task", action="append", default=None, help="task name filter, repeatable")
    p_audit.add_argument("--robot", action="append", default=None, help="robot/hand filter, repeatable")
    p_audit.add_argument(
        "--select",
        choices=["smallest", "largest", "first"],
        default="smallest",
        help="which episodes to pick when --limit is used",
    )
    p_audit.add_argument("--no-progress", action="store_true")
    p_audit.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="audit every Nth frame (faster; disables timestamp-gap warnings)",
    )
    p_audit.set_defaults(func=_cmd_audit)

    p_syn = sub.add_parser(
        "synthetic", help="generate a synthetic G1 dataset (good/warn/corrupt episodes)"
    )
    p_syn.add_argument("out", help="output dataset directory")
    p_syn.set_defaults(func=_cmd_synthetic)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except AuditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
