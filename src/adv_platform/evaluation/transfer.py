"""Paired transfer evaluation for offline image classifiers."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import TypedDict

import torch
from torch import nn
from torch.utils.data import DataLoader

from adv_platform.attacks.base import BaseAttack
from adv_platform.attacks.gradient import _validate_batch, _validate_settings
from adv_platform.evaluation.evaluator import Probe, _inside_bounds, _probe_rng
from adv_platform.utils.seed import capture_rng_state, restore_rng_state

AttackFactory = Callable[[dict[str, object]], BaseAttack]


class TransferReport(TypedDict):
    """Counts and accuracy fractions, with surrogate rows and target columns."""

    models: list[str]
    num_samples: int
    clean_correct: dict[str, int]
    clean_acc: dict[str, float]
    robust_correct: dict[str, dict[str, int]]
    transfer_robust_acc: dict[str, dict[str, float]]
    transfer_asr: dict[str, dict[str, float | None]]
    bounds_valid: bool


def evaluate_transfer_matrix(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    attack_builder: AttackFactory,
    *,
    device: torch.device,
    eps: float,
    norm: str = "Linf",
    max_samples: int | None = None,
    seed: int = 42,
) -> TransferReport:
    """Evaluate paired [B,C,H,W] pixels and [B] labels with isolated probe randomness."""
    _validate_settings(norm, eps)
    if not models:
        raise ValueError("Transfer evaluation requires at least one model")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")

    count = 0
    clean = dict.fromkeys(models, 0)
    robust = {name: dict.fromkeys(models, 0) for name in models}
    original_rng = capture_rng_state()
    try:
        probe = Probe(attack_builder({
            "name": "pgd", "norm": norm, "eps": eps,
            "alpha": 2 / 255 if norm == "Linf" else 0.1,
            "steps": 20, "random_start": True, "restarts": 1,
        }), eps, norm)
        with ExitStack() as contexts:
            for model in models.values():
                contexts.enter_context(BaseAttack.attack_context(model))
            for batch, (images, labels) in enumerate(loader):
                if max_samples is not None:
                    images, labels = images[:max_samples - count], labels[:max_samples - count]
                images, labels = images.to(device), labels.to(device)
                _validate_batch(images, labels)
                with torch.no_grad():
                    correct = {
                        target: model(images).argmax(dim=1).eq(labels)
                        for target, model in models.items()
                    }
                    for target, mask in correct.items():
                        clean[target] += mask.sum().item()

                for source, model in models.items():
                    with _probe_rng(seed, "pgd20", batch):
                        candidate = probe.attack(model, images, labels).detach()
                    if (candidate.shape, candidate.device, candidate.dtype) != (
                        images.shape, images.device, images.dtype,
                    ):
                        raise ValueError("Transfer probe changed image shape, device, or dtype")
                    if not _inside_bounds(probe, images, candidate):
                        raise ValueError(f"Transfer probe from {source!r} exceeded pixel or norm bounds")
                    with torch.no_grad():
                        for target, target_model in models.items():
                            observed = target_model(candidate).argmax(dim=1).eq(labels)
                            robust[source][target] += (observed & correct[target]).sum().item()
                count += len(labels)
                if count == max_samples:
                    break
    finally:
        restore_rng_state(original_rng)
    if not count:
        raise ValueError("Transfer evaluation loader is empty")
    return {
        "models": list(models),
        "num_samples": count,
        "clean_correct": clean,
        "clean_acc": {target: hits / count for target, hits in clean.items()},
        "robust_correct": robust,
        "transfer_robust_acc": {
            source: {target: hits / count for target, hits in row.items()}
            for source, row in robust.items()
        },
        "transfer_asr": {
            source: {
                target: (clean[target] - hits) / clean[target] if clean[target] else None
                for target, hits in row.items()
            }
            for source, row in robust.items()
        },
        "bounds_valid": True,
    }
