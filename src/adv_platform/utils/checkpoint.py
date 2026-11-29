"""Schema and single-file atomic I/O for project checkpoints."""

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypedDict

import torch
from torch import Tensor

from adv_platform.utils.seed import RNGState


class _OptionalMetadata(TypedDict, total=False):
    git_dirty: bool | None
    torch_version: str
    cuda_version: str | None
    ema_weights_exported: bool


class ExperimentMetadata(_OptionalMetadata):
    """Provenance shared by checkpoints and JSON evaluation reports."""

    git_commit: str | None
    config: dict[str, Any]
    seed: int
    gpu_name: str | None
    timestamp: str


class _OptionalCheckpoint(TypedDict, total=False):
    scaler_state_dict: dict[str, Any] | None
    loader_rng_state: dict[str, Tensor]
    best_clean_acc: float | None
    ema_state_dict: dict[str, Any]
    training_model_state_dict: dict[str, Any]


class Checkpoint(_OptionalCheckpoint):
    """State at the end of a completed, zero-based training epoch."""

    epoch: int
    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    scheduler_state_dict: dict[str, Any] | None
    best_robust_acc: float | None
    rng_state: RNGState
    metadata: ExperimentMetadata


def _git_output(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def experiment_metadata(config: dict[str, Any], seed: int, device: torch.device) -> ExperimentMetadata:
    """Record commit, worktree state, effective config and runtime versions."""
    git_status = _git_output("status", "--porcelain")
    return {
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_status) if git_status is not None else None,
        "config": config,
        "seed": seed,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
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
    if type(checkpoint["epoch"]) is not int or checkpoint["epoch"] < 0:
        raise ValueError(f"Checkpoint {path} has an invalid epoch")
    return checkpoint
