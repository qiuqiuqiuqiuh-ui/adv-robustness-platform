"""Schema and single-file atomic I/O for project checkpoints."""

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypedDict

import torch

from adv_platform.utils.seed import RNGState


class _OptionalMetadata(TypedDict, total=False):
    git_dirty: bool
    torch_version: str
    cuda_version: str | None


class ExperimentMetadata(_OptionalMetadata):
    """Provenance shared by checkpoints and JSON evaluation reports."""

    git_commit: str | None
    config: dict[str, Any]
    seed: int
    gpu_name: str | None
    timestamp: str


class _OptionalCheckpoint(TypedDict, total=False):
    scaler_state_dict: dict[str, Any] | None


class Checkpoint(_OptionalCheckpoint):
    """State at the end of a completed, zero-based training epoch."""

    epoch: int
    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    scheduler_state_dict: dict[str, Any] | None
    best_robust_acc: float | None
    rng_state: RNGState
    metadata: ExperimentMetadata


def experiment_metadata(config: dict[str, Any], seed: int, device: torch.device) -> ExperimentMetadata:
    """Record the checked-out commit, effective config and selected compute device."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "git_commit": revision,
        "config": config,
        "seed": seed,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def save_checkpoint(path: str | Path, checkpoint: Checkpoint) -> None:
    """Flush and atomically replace a checkpoint using a temporary sibling file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="wb", prefix=f".{target.name}-", suffix=".tmp",
                              dir=target.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            torch.save(checkpoint, temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Checkpoint:
    """Read a restricted weights-only checkpoint and check required schema fields."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint {path} must contain a dictionary")
    missing = Checkpoint.__required_keys__ - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint {path} is missing fields: {', '.join(sorted(missing))}")
    return checkpoint
