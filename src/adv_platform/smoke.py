"""Minimal offline forward, update, checkpoint and evaluation smoke path."""

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

from adv_platform.evaluation.schema import EvaluationReport
from adv_platform.models.resnet_cifar import build_model
from adv_platform.utils.checkpoint import Checkpoint, experiment_metadata
from adv_platform.utils.config import resolve_device
from adv_platform.utils.logging import JsonlLogger
from adv_platform.utils.resume import CheckpointManager
from adv_platform.utils.seed import capture_rng_state, seed_everything


def _batch(seed: int, count: int, classes: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Produce independent synthetic float32 RGB images and int64 labels on device."""
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand((count, 3, 32, 32), generator=generator)
    labels = torch.randint(classes, (count,), generator=generator)
    return images.to(device), labels.to(device)


def _setup(config: dict[str, Any]) -> tuple[nn.Module, torch.device]:
    """Initialize the same classifier for smoke training and evaluation."""
    seed_everything(config["seed"])
    device = resolve_device(config["device"])
    if device.type == "cpu":
        torch.set_num_threads(config["training"]["cpu_threads"])
    return build_model(**config["model"]).to(device), device


def train_smoke(config: dict[str, Any]) -> Path:
    """Run one supervised update per synthetic epoch and publish latest.pt."""
    model, device = _setup(config)
    images, labels = _batch(config["seed"], config["data"]["batch_size"],
                            config["model"]["num_classes"], device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["optimizer"]["lr"])
    paths = config["paths"]
    manager = CheckpointManager(paths["checkpoint_dir"])
    resume = manager.restore(config["resume"], model, optimizer)
    metadata = experiment_metadata(config, config["seed"], device)
    manager.write_metadata(metadata)
    logger = JsonlLogger(Path(paths["log_dir"]) / "train.jsonl")
    model.train()
    epochs = config["training"]["epochs"]
    if epochs < 1:
        raise ValueError("epochs must be positive")
    for epoch in range(resume.start_epoch, epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = functional.cross_entropy(model(images), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Smoke training produced a nonfinite loss")
        loss.backward()
        optimizer.step()

        checkpoint: Checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None,
            "best_robust_acc": resume.best_robust_acc,
            "rng_state": capture_rng_state(),
            "metadata": metadata,
        }
        manager.save_epoch(checkpoint)
        logger.log("smoke_train", epoch=epoch, train_loss=loss.item(),
                   checkpoint=str(manager.latest))
    return manager.latest


def evaluate_smoke(config: dict[str, Any]) -> Path:
    """Load the smoke model and report clean accuracy on a separate synthetic batch."""
    model, device = _setup(config)
    paths = config["paths"]
    manager = CheckpointManager(paths["checkpoint_dir"])
    resume = config["resume"] or "auto"
    loaded = manager.load(resume)
    if loaded is None:
        raise FileNotFoundError(f"No smoke checkpoint in {manager.directory}")
    source, checkpoint = loaded
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    images, labels = _batch(config["seed"] + 1, config["data"]["batch_size"],
                            config["model"]["num_classes"], device)
    with torch.inference_mode():
        accuracy = (model(images).argmax(dim=1) == labels).float().mean().item()

    report: EvaluationReport = {
        "clean_acc": accuracy,
        "robust_acc": {},
        "epsilon_curves": {},
        "sanity_checks": {},
        "num_samples": len(labels),
        "checkpoint": str(source),
        "metadata": experiment_metadata(config, config["seed"], device),
    }
    target = Path(paths["report_dir"]) / "eval_report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                      encoding="utf-8")
    JsonlLogger(Path(paths["log_dir"]) / "evaluate.jsonl").log(
        "smoke_evaluate", clean_acc=accuracy, report=str(target)
    )
    return target
