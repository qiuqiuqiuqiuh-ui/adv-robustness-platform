"""Batch evaluation with bounded-memory calibration and perturbation statistics."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, SequentialSampler

from adv_platform.attacks.base import BaseAttack
from adv_platform.evaluation.resume import (
    EvaluationPaused,
    load_evaluation_state,
    save_evaluation_state,
)
from adv_platform.utils.seed import capture_rng_state, restore_rng_state, seed_everything


class Metrics(TypedDict):
    """Summary over the selected examples."""

    accuracy: float
    loss: float
    confidence: float
    ece: float


class ProbeMetrics(Metrics):
    """Classification metrics and probe-specific cost and validity."""

    robust_accuracy: float
    seconds_per_sample: float
    seconds_per_batch: float
    peak_cuda_bytes: int | None
    bounds_valid: bool


@dataclass(frozen=True)
class Probe:
    """A batch probe with the pixel-space norm and budget to validate."""

    attack: BaseAttack
    eps: float
    norm: str = "Linf"


@dataclass(frozen=True)
class Examples:
    """Small detached CPU sample for evaluating and plotting predictions."""

    clean: Tensor
    adversarial: Tensor
    labels: Tensor
    clean_logits: Tensor
    adversarial_logits: Tensor


@dataclass(frozen=True)
class Results:
    """Clean and per-probe statistics with one optional sample visualization."""

    num_samples: int
    clean: Metrics
    probes: dict[str, ProbeMetrics]
    examples: Examples | None


class _Accumulator:
    def __init__(self, bins: int) -> None:
        self.count = 0
        self.correct = 0
        self.confidence = 0.0
        self.loss = 0.0
        self.counts = torch.zeros(bins, dtype=torch.float64)
        self.confidences = torch.zeros_like(self.counts)
        self.correct_bins = torch.zeros_like(self.counts)

    def update(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Accumulate counts from [B,K] floating logits and [B] int64 labels."""
        logits = logits.detach().float()
        confidence, predictions = logits.softmax(1).max(dim=1)
        correct = predictions == labels
        self.count += len(labels)
        self.correct += correct.sum().item()
        self.confidence += confidence.sum().item()
        self.loss += F.cross_entropy(logits, labels, reduction="sum").item()

        confidence = confidence.cpu().double()
        index = (confidence * len(self.counts)).long().clamp(max=len(self.counts) - 1)
        self.counts += torch.bincount(index, minlength=len(self.counts))
        self.confidences.index_add_(0, index, confidence)
        self.correct_bins.index_add_(0, index, correct.cpu().double())
        return correct

    def summarize(self) -> Metrics:
        """Equal-width, top-label ECE is the count-weighted confidence gap."""
        return {
            "accuracy": self.correct / self.count,
            "loss": self.loss / self.count,
            "confidence": self.confidence / self.count,
            "ece": (self.confidences - self.correct_bins).abs().sum().item() / self.count,
        }


@dataclass
class _ProbeStats:
    classes: _Accumulator
    robust_correct: int = 0
    elapsed: float = 0.0
    batches: int = 0
    peak_bytes: int | None = None
    valid: bool = True


@contextmanager
def _probe_rng(seed: int, name: str, batch: int) -> Iterator[None]:
    """Isolate a deterministic probe/batch stream, including other visible CUDA devices."""
    digest = blake2b(f"{seed}:{batch}:{name}".encode(), digest_size=4).digest()
    original_state = capture_rng_state()
    try:
        seed_everything(int.from_bytes(digest, "little"))
        yield
    finally:
        restore_rng_state(original_state)


def _apply_probe(
    probe: Probe, model: nn.Module, images: Tensor, labels: Tensor
) -> tuple[Tensor, float, int | None]:
    cuda = images.is_cuda
    if cuda:
        torch.cuda.synchronize(images.device)
        torch.cuda.reset_peak_memory_stats(images.device)
    start = perf_counter()
    candidate = probe.attack(model, images, labels).detach()
    if cuda:
        torch.cuda.synchronize(images.device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(images.device) if cuda else None
    if (candidate.shape, candidate.dtype, candidate.device) != (
        images.shape, images.dtype, images.device,
    ):
        raise ValueError("Probe must return the input device, dtype, and shape")
    if not torch.isfinite(candidate).all():
        raise ValueError("Probe returned nonfinite pixels")
    return candidate, elapsed, peak


def _inside_bounds(probe: Probe, images: Tensor, candidate: Tensor) -> bool:
    if probe.norm not in ("Linf", "L2"):
        raise ValueError("Probe norm must be Linf or L2")
    distance = torch.linalg.vector_norm(
        (candidate.float() - images.float()).flatten(1),
        ord=torch.inf if probe.norm == "Linf" else 2,
        dim=1,
    )
    return bool(
        torch.all((candidate >= 0) & (candidate <= 1))
        and torch.all(distance <= probe.eps + (1e-6 if probe.norm == "Linf" else 1e-5))
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    probes: Mapping[str, Probe],
    *,
    device: torch.device,
    max_samples: int | None = None,
    ece_bins: int = 15,
    example_probe: str | None = None,
    example_count: int = 4,
    seed: int | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_identity: dict[str, Any] | None = None,
    max_batches: int | None = None,
) -> Results:
    """Evaluate paired [B,C,H,W] float pixels / [B] int64 labels.

    Optional snapshots require deterministic sequential data and a caller-supplied
    identity binding weights, dataset, attack configuration, code and runtime.
    A batch is committed only after every probe succeeds. A bounded invocation
    raises EvaluationPaused without returning a partial Results object.
    """
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    if ece_bins < 1 or example_count < 1:
        raise ValueError("ece_bins and example_count must be positive")
    if max_batches is not None and (max_batches < 1 or checkpoint_path is None):
        raise ValueError("max_batches requires a positive limit and checkpoint_path")
    clean = _Accumulator(ece_bins)
    observed = {name: _ProbeStats(_Accumulator(ece_bins)) for name in probes}
    example_batches: list[tuple[Tensor, ...]] = []
    remaining_examples = example_count
    if seed is None:
        seed = torch.initial_seed()
    start_batch = 0
    target = None
    snapshot_path = Path(checkpoint_path) if checkpoint_path is not None else None
    identity = None
    if snapshot_path is not None:
        if not checkpoint_identity:
            raise ValueError("Resumable evaluation requires checkpoint_identity")
        if (not isinstance(loader.sampler, SequentialSampler) or loader.drop_last
                or loader.batch_size is None):
            raise ValueError("Resumable evaluation requires fixed sequential batches, no drop_last")
        target = min(len(loader.dataset), max_samples or len(loader.dataset))
        identity = {
            "caller": checkpoint_identity, "target": target, "dataset_size": len(loader.dataset),
            "batch_size": loader.batch_size, "seed": seed, "ece_bins": ece_bins,
            "example_probe": example_probe, "example_count": example_count,
            "probes": [(name, probe.eps, probe.norm) for name, probe in probes.items()],
        }
        if snapshot_path.exists():
            state = load_evaluation_state(snapshot_path)
            if state.get("identity") != identity:
                raise ValueError("Evaluation checkpoint identity mismatch; refusing mixed results")
            start_batch = state["next_batch"]
            if (type(start_batch) is not int or not 0 <= start_batch <= len(loader)
                    or state["clean"]["count"] != min(start_batch * loader.batch_size, target)):
                raise ValueError("Invalid evaluation checkpoint coverage")
            clean.__dict__.update(state["clean"])
            for name, stats in observed.items():
                saved = state["observed"][name]
                stats.classes.__dict__.update(saved["classes"])
                for key in ("robust_correct", "elapsed", "batches", "peak_bytes", "valid"):
                    setattr(stats, key, saved[key])
                if (stats.classes.count != clean.count or stats.batches != start_batch
                        or not 0 <= stats.robust_correct <= clean.correct):
                    raise ValueError("Inconsistent evaluation checkpoint probe coverage")
            for accumulator in [clean, *(stats.classes for stats in observed.values())]:
                if (accumulator.counts.shape != (ece_bins,)
                        or accumulator.counts.sum().item() != clean.count
                        or not 0 <= accumulator.correct <= clean.count):
                    raise ValueError("Invalid evaluation checkpoint metric counts")
            example_batches = state["example_batches"]
            remaining_examples = state["remaining_examples"]
            print(f"EVAL_RESUMED samples={clean.count}/{target} next_batch={start_batch}", flush=True)

    completed_this_run = 0
    with BaseAttack.attack_context(model):
        for batch, (images, labels) in enumerate(loader):
            if batch < start_batch:
                continue
            if max_samples is not None and clean.count >= max_samples:
                break
            if max_samples is not None:
                remaining = max_samples - clean.count
                images, labels = images[:remaining], labels[:remaining]
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                logits_clean = model(images)
                clean_correct = clean.update(logits_clean, labels)
            for name, probe in probes.items():
                stats = observed[name]
                with _probe_rng(seed, name, batch):
                    adversarial, elapsed, peak = _apply_probe(probe, model, images, labels)
                    with torch.no_grad():
                        logits_adv = model(adversarial)
                        correct = stats.classes.update(logits_adv, labels)
                        stats.robust_correct += (correct & clean_correct).sum().item()
                        stats.valid &= _inside_bounds(probe, images, adversarial)
                stats.elapsed += elapsed
                stats.batches += 1
                if peak is not None:
                    stats.peak_bytes = max(stats.peak_bytes or 0, peak)
                if name == example_probe and remaining_examples:
                    count = min(remaining_examples, len(labels))
                    example_batches.append(tuple(
                        tensor[:count].detach().cpu().clone()
                        for tensor in (images, adversarial, labels, logits_clean, logits_adv)
                    ))
                    remaining_examples -= count
            completed_this_run += 1
            if snapshot_path is not None:
                save_evaluation_state(snapshot_path, {
                    "schema_version": 1, "identity": identity, "next_batch": batch + 1,
                    "clean": vars(clean),
                    "observed": {
                        name: {**vars(stats), "classes": vars(stats.classes)}
                        for name, stats in observed.items()
                    },
                    "example_batches": example_batches, "remaining_examples": remaining_examples,
                })
                print(f"EVAL_CHECKPOINT samples={clean.count}/{target} batches={batch + 1}",
                      flush=True)
                if (max_batches is not None and completed_this_run >= max_batches
                        and clean.count < target):
                    raise EvaluationPaused(clean.count, target, snapshot_path)
            if max_samples is not None and clean.count >= max_samples:
                break
    if not clean.count:
        raise ValueError("Evaluation loader is empty")
    probe_metrics: dict[str, ProbeMetrics] = {
        name: {
            **stats.classes.summarize(),
            "robust_accuracy": stats.robust_correct / clean.count,
            "seconds_per_sample": stats.elapsed / clean.count,
            "seconds_per_batch": stats.elapsed / stats.batches,
            "peak_cuda_bytes": stats.peak_bytes,
            "bounds_valid": stats.valid,
        }
        for name, stats in observed.items()
    }
    examples = None
    if example_batches:
        examples = Examples(*(torch.cat(parts) for parts in zip(*example_batches)))
    return Results(clean.count, clean.summarize(), probe_metrics, examples)
