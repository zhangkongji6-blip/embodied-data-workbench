#!/usr/bin/env python3
"""Smoke-test the exported LeRobot dataset and an ACT forward pass on CPU.

Usage (inside the LeRobot venv):
    python scripts/act_smoke.py \
        --dataset-root runs/lerobot_g1_make_the_bed_subset \
        --repo-id zhangkongji6-blip/g1_make_the_bed_act_subset
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def _patch_torch_compile() -> None:
    """LeRobot 0.7.1 imports its praxis policy at package import time and passes
    a test-only torch.compile option not accepted by torch 2.7–2.9 CPU wheels.
    Filter only those ``test_configs.*`` keys; ACT itself is unaffected."""
    import torch

    if getattr(torch.compile, "_dsh_compat", False):
        return
    original = torch.compile

    def compat_compile(model=None, *args, **kwargs):
        options = kwargs.get("options")
        if isinstance(options, dict):
            kwargs["options"] = {
                key: value
                for key, value in options.items()
                if not str(key).startswith("test_configs.")
            }
        return original(model, *args, **kwargs)

    compat_compile._dsh_compat = True  # type: ignore[attr-defined]
    torch.compile = compat_compile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", default="runs/lerobot_g1_make_the_bed_subset"
    )
    parser.add_argument(
        "--repo-id", default="zhangkongji6-blip/g1_make_the_bed_act_subset"
    )
    parser.add_argument("--frame-index", type=int, default=60)
    parser.add_argument("--chunk-size", type=int, default=8)
    args = parser.parse_args()

    os.environ.setdefault(
        "HF_HOME", str(Path(__file__).resolve().parents[1] / "hf_cache")
    )
    _patch_torch_compile()
    import torch

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_policy

    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=args.dataset_root,
        video_backend="pyav",
    )
    print(
        f"Loaded LeRobot dataset: {len(dataset)} frames, "
        f"{dataset.meta.total_episodes} episodes, fps={dataset.meta.fps}"
    )
    policy_config = ACTConfig(
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=2,
        n_decoder_layers=1,
        use_vae=False,
        dropout=0.0,
        pretrained_backbone_weights=None,
    )
    policy = make_policy(policy_config, ds_meta=dataset.meta)
    policy.train()
    print(
        f"ACT policy created: {sum(p.numel() for p in policy.parameters()):,} params"
    )

    base = args.frame_index
    observation = dataset[base]
    actions = [
        dataset[base + offset]["action"] for offset in range(args.chunk_size)
    ]
    batch = {
        key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
        for key, value in observation.items()
        if key.startswith("observation.")
    }
    batch["action"] = torch.stack(actions).unsqueeze(0)
    batch["action_is_pad"] = torch.zeros(
        (1, args.chunk_size), dtype=torch.bool
    )
    print(
        "Batch:",
        {
            key: tuple(value.shape) if hasattr(value, "shape") else type(value).__name__
            for key, value in batch.items()
        },
    )
    started = time.time()
    with torch.no_grad():
        loss, loss_dict = policy(batch)
    print(
        f"ACT forward OK in {time.time() - started:.2f}s: "
        f"loss={float(loss):.4f} dict={loss_dict}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
