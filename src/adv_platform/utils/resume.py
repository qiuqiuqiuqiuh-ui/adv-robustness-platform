"""Epoch checkpoint retention and deterministic restart."""

import json
import os
import pickle
import shutil
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from adv_platform.utils.checkpoint import (
    Checkpoint,
    ExperimentMetadata,
    load_checkpoint,
    save_checkpoint,
)
from adv_platform.utils.seed import restore_rng_state

if TYPE_CHECKING:
    from adv_platform.defenses.ema import ModelEMA

# The weights-only loader can raise IndexError on malformed pickle streams.
_LOAD_ERRORS = (OSError, RuntimeError, EOFError, ValueError, IndexError, pickle.UnpicklingError)


@dataclass(frozen=True)
class ResumeState:
    """The next epoch and scores of readable best checkpoints in this run directory."""

    start_epoch: int = 0
    best_robust_acc: float | None = None
    best_clean_acc: float | None = None


def _copy_atomic(source: Path, target: Path) -> None:
    """Flush a copy in the destination filesystem before replacing the visible file."""
    with NamedTemporaryFile(
        mode="wb", prefix=f".{target.name}-", suffix=".tmp", dir=target.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, temporary, length=1024 * 1024)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            os.replace(temporary_path, target)
        finally:
            temporary.close()
            temporary_path.unlink(missing_ok=True)


class CheckpointManager:
    """Publish epoch checkpoints to a local disk or a mounted Drive destination."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.latest = self.directory / "latest.pt"
        self.previous = self.directory / "latest_prev.pt"
        self.best = self.directory / "best_robust.pt"
        self.best_clean = self.directory / "best_clean.pt"

    def load(self, resume: str | Path) -> tuple[Path, Checkpoint] | None:
        """Return the actual path and state from an explicit file or valid auto candidate."""
        if resume != "auto":
            path = Path(resume).expanduser().resolve()
            return path, load_checkpoint(path)
        errors: list[Exception] = []
        for candidate in (self.latest, self.previous):
            if candidate.is_file():
                try:
                    return candidate, load_checkpoint(candidate)
                except _LOAD_ERRORS as exc:
                    errors.append(exc)
                    warnings.warn(f"Ignoring unreadable checkpoint {candidate}", stacklevel=2)
        if errors:
            raise RuntimeError(f"No valid checkpoint found in {self.directory}") from errors[-1]
        return None

    def save_epoch(
        self,
        checkpoint: Checkpoint,
        *,
        val_robust_acc: float | None = None,
        val_clean_acc: float | None = None,
        loader_generators: Mapping[str, torch.Generator] | None = None,
        export_model_state_dict: dict[str, Any] | None = None,
    ) -> float | None:
        """Publish the epoch and opt-in validation winners, returning the best robust score."""
        for name, score in (("val_robust_acc", val_robust_acc), ("val_clean_acc", val_clean_acc)):
            if score is not None and not 0 <= score <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        new_state = checkpoint.copy()
        if export_model_state_dict is not None and "ema_state_dict" not in checkpoint:
            raise ValueError("Exporting EMA weights requires their training checkpoint state")
        if loader_generators:
            new_state["loader_rng_state"] = {
                key: generator.get_state() for key, generator in loader_generators.items()
            }
        robust_best = self._persisted_best(self.best, "best_robust_acc")
        clean_best = self._persisted_best(self.best_clean, "best_clean_acc")
        improved_robust = val_robust_acc is not None and (
            robust_best is None or val_robust_acc > robust_best
        )
        improved_clean = val_clean_acc is not None and (
            clean_best is None or val_clean_acc > clean_best
        )
        new_state["best_robust_acc"] = val_robust_acc if improved_robust else robust_best
        new_state["best_clean_acc"] = val_clean_acc if improved_clean else clean_best
        self.directory.mkdir(parents=True, exist_ok=True)

        with TemporaryDirectory(prefix="adv-platform-checkpoint-") as scratch:
            staged = Path(scratch) / "epoch.pt"
            save_checkpoint(staged, new_state)
            load_checkpoint(staged)
            if self.latest.is_file():
                backup = Path(scratch) / "previous.pt"
                try:
                    shutil.copyfile(self.latest, backup)
                    load_checkpoint(backup)
                except _LOAD_ERRORS:
                    warnings.warn(
                        f"Preserving previous checkpoint because {self.latest} is unreadable",
                        stacklevel=2,
                    )
                else:
                    _copy_atomic(backup, self.previous)
            if improved_robust or improved_clean:
                winner = staged
                if export_model_state_dict is not None:
                    winner = Path(scratch) / "winner.pt"
                    inference_state = new_state.copy()
                    inference_state["training_model_state_dict"] = new_state["model_state_dict"]
                    inference_state["model_state_dict"] = export_model_state_dict
                    inference_state["metadata"] = {**new_state["metadata"], "ema_weights_exported": True}
                    save_checkpoint(winner, inference_state)
                    load_checkpoint(winner)
                if improved_robust:
                    _copy_atomic(winner, self.best)
                if improved_clean:
                    _copy_atomic(winner, self.best_clean)
            _copy_atomic(staged, self.latest)
        return new_state["best_robust_acc"]

    @staticmethod
    def _persisted_best(
        path: Path, metric: Literal["best_robust_acc", "best_clean_acc"]
    ) -> float | None:
        if not path.is_file():
            return None
        try:
            score = load_checkpoint(path).get(metric)
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError(f"Invalid {metric}")
        except _LOAD_ERRORS:
            warnings.warn(f"Ignoring unreadable checkpoint {path}", stacklevel=2)
            return None
        return float(score)

    def restore(
        self,
        resume: str | Path | None,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler | None = None,
        scaler: torch.amp.GradScaler | None = None,
        *,
        loader_generators: Mapping[str, torch.Generator] | None = None,
        ema: "ModelEMA | None" = None,
    ) -> ResumeState:
        """Restore train state at an epoch boundary and return the next epoch."""
        loaded = self.load(resume) if resume is not None else None
        if loaded is None:
            return ResumeState()
        _, checkpoint = loaded

        scheduler_state = checkpoint["scheduler_state_dict"]
        scaler_state = checkpoint.get("scaler_state_dict")
        if (scheduler is None) != (scheduler_state is None):
            raise ValueError("The checkpoint scheduler differs from the current run")
        if (scaler is None) != (scaler_state is None):
            raise ValueError("The checkpoint AMP scaler differs from the current run")
        loader_states = checkpoint.get("loader_rng_state", {})
        if loader_generators and set(loader_generators) != set(loader_states):
            raise ValueError("The checkpoint DataLoader generators differ from the current run")

        ema_state = checkpoint.get("ema_state_dict")
        if (ema is None) != (ema_state is None):
            raise ValueError("The checkpoint EMA mode differs from the current run")
        training_weights = checkpoint["model_state_dict"]
        if checkpoint["metadata"].get("ema_weights_exported", False):
            training_weights = checkpoint.get("training_model_state_dict")
            if training_weights is None:
                raise ValueError("The EMA export is missing original training weights")
        if ema is not None and ema_state is not None:
            ema.load_state_dict(ema_state)
        model.load_state_dict(training_weights)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        if scaler is not None and scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        if loader_generators:
            for key, generator in loader_generators.items():
                generator.set_state(loader_states[key].cpu())
        restore_rng_state(checkpoint["rng_state"])
        return ResumeState(
            start_epoch=checkpoint["epoch"] + 1,
            best_robust_acc=self._persisted_best(self.best, "best_robust_acc"),
            best_clean_acc=self._persisted_best(self.best_clean, "best_clean_acc"),
        )

    def write_metadata(self, metadata: ExperimentMetadata) -> Path:
        """Persist experiment provenance as atomic, human-readable JSON."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="adv-platform-metadata-") as scratch:
            staged = Path(scratch) / "metadata.json"
            staged.write_text(
                json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                encoding="utf-8",
            )
            target = self.directory / staged.name
            _copy_atomic(staged, target)
        return target
