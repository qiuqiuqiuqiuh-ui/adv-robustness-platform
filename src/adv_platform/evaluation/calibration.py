"""CPU prototype for post-hoc calibration of frozen classifier logits."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from adv_platform.data.cifar10 import split_train_val_indices

Method = Literal["clean_ts", "adv_ts", "mix_ts", "margin_only", "stability_only", "ms_ts"]
_FEATURES = {"margin_only": ("margin",), "stability_only": ("stability",),
             "ms_ts": ("margin", "stability")}
_MAX_LOG_T = math.log(20.0)


@dataclass(frozen=True)
class ValidationSplit:
    """Independently defined source partition and ordered original dataset indices."""

    source_partition: str
    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            not self.source_partition.endswith("/train") or not self.indices
            or any(type(index) is not int or index < 0 for index in self.indices)
            or len(set(self.indices)) != len(self.indices)
        ):
            raise ValueError("Expected a training partition and unique nonnegative validation IDs")

    @classmethod
    def cifar10(cls, *, seed: int = 42, val_size: int = 5000) -> "ValidationSplit":
        """Build the ordered validation IDs from the existing 50,000-image train split."""
        _, validation = split_train_val_indices(50000, val_size=val_size, seed=seed)
        return cls("cifar10/train", tuple(validation))


@dataclass(frozen=True)
class ValidationCache:
    """One fit domain with [N,C] logits, [N] labels/IDs and optional [N] stability."""

    source_partition: str
    split: str
    domain: str
    logits: Tensor
    labels: Tensor
    sample_ids: Tensor
    instability: Tensor | None = None


def _cpu_float(value: Tensor, name: str) -> Tensor:
    if not value.is_floating_point():
        raise ValueError(f"{name} must be floating point")
    checked = value.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(checked).all():
        raise ValueError(f"{name} must be finite")
    return checked


def _logits(value: Tensor) -> Tensor:
    if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] < 2:
        raise ValueError("logits must have shape [N,C], N >= 1, C >= 2")
    return _cpu_float(value, "logits")


def _labels(value: Tensor, logits: Tensor) -> Tensor:
    checked = value.detach().cpu()
    if (
        checked.dtype != torch.int64 or checked.shape != (len(logits),)
        or (checked < 0).any() or (checked >= logits.shape[1]).any()
    ):
        raise ValueError("labels must be int64 [N] class indices")
    return checked


def instability_from_logits(logits: Tensor, noisy_logits: Tensor) -> Tensor:
    """Mean absolute change in base top-label probability, over [N,P,C] noisy logits."""
    base = _logits(logits)
    noisy = _cpu_float(noisy_logits, "noisy logits")
    if noisy.ndim != 3 or noisy.shape[1] < 1 or noisy.shape[::2] != base.shape:
        raise ValueError("noisy logits must have shape [N,P,C], P >= 1")
    top_label = base.argmax(dim=1)
    confidence = base.softmax(dim=1).gather(1, top_label[:, None]).squeeze(1)
    index = top_label[:, None, None].expand(-1, noisy.shape[1], 1)
    probe_confidence = noisy.softmax(dim=2).gather(2, index).squeeze(2)
    return (probe_confidence - confidence[:, None]).abs().mean(dim=1)


@torch.no_grad()
def probe_neighborhood(
    model: nn.Module,
    images: Tensor,
    *,
    sigma: float,
    generator: torch.Generator,
    repeats: int = 4,
) -> tuple[Tensor, Tensor]:
    """Return raw [N,C] logits and CPU float64 [N] instability from [N,C,H,W] pixels."""
    if type(repeats) is not int or repeats < 1 or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected at least one repeat and a finite nonnegative pixel sigma")
    if (
        images.ndim != 4 or not images.numel() or not images.is_floating_point()
        or not torch.isfinite(images).all() or (images < 0).any() or (images > 1).any()
    ):
        raise ValueError("images must be finite floating [N,C,H,W] pixels in [0,1]")
    if any(module.training for module in model.modules()):
        raise ValueError("Neighborhood probing requires the entire classifier in eval mode")
    if generator.device != images.device:
        raise ValueError("Neighborhood RNG and images must use the same device")
    logits = model(images)
    noisy_logits = []
    for _ in range(repeats):
        noise = torch.randn(images.shape, dtype=images.dtype, device=images.device, generator=generator)
        noisy_logits.append(model((images + sigma * noise).clamp(0, 1)))
    return logits, instability_from_logits(logits, torch.stack(noisy_logits, dim=1))


def _features(logits: Tensor, instability: Tensor | None, names: tuple[str, ...]) -> Tensor:
    features = []
    if "margin" in names:
        top = logits.topk(2, dim=1).values
        features.append(top[:, 0] - top[:, 1])
    if "stability" in names:
        if instability is None or instability.shape != (len(logits),):
            raise ValueError("This calibration method requires instability with shape [N]")
        instability = _cpu_float(instability, "instability")
        if (instability < 0).any() or (instability > 1).any():
            raise ValueError("instability must be in [0,1]")
        features.append(instability)
    return torch.stack(features, dim=1)


def _log_temperature(raw: Tensor) -> Tensor:
    return raw.clamp(-_MAX_LOG_T, _MAX_LOG_T)


@dataclass(frozen=True)
class Calibrator:
    """Fitted CPU parameters, with validation-derived feature scaling for MS-TS."""

    coefficients: Tensor
    feature_mean: Tensor | None = None
    feature_scale: Tensor | None = None
    feature_names: tuple[str, ...] = ()

    def _temperatures(self, logits: Tensor, instability: Tensor | None) -> Tensor:
        if self.feature_mean is None:
            raw = self.coefficients[0].expand(len(logits))
        else:
            assert self.feature_scale is not None
            values = _features(logits, instability, self.feature_names)
            features = (values - self.feature_mean) / self.feature_scale
            raw = self.coefficients[0] + features @ self.coefficients[1:]
        return _log_temperature(raw).exp()

    def temperatures(self, logits: Tensor, instability: Tensor | None = None) -> Tensor:
        """Return detached CPU float64 positive temperatures of shape [N]."""
        return self._temperatures(_logits(logits), instability)

    def transform(self, logits: Tensor, instability: Tensor | None = None) -> Tensor:
        """Return CPU float64 calibrated logits [N,C] for a fixed input batch."""
        checked = _logits(logits)
        temperature = self._temperatures(checked, instability)
        return (checked - checked.amax(dim=1, keepdim=True)) / temperature[:, None]


def _validation_tensors(
    cache: ValidationCache, domain: str, validation: ValidationSplit,
) -> tuple[Tensor, Tensor]:
    if cache.split != "val" or cache.domain != domain:
        raise ValueError(f"Fitting requires a {domain} validation cache")
    logits = _logits(cache.logits)
    labels = _labels(cache.labels, logits)
    ids = cache.sample_ids.detach().cpu()
    if (
        cache.source_partition != validation.source_partition
        or ids.dtype != torch.int64 or ids.shape != labels.shape
        or tuple(ids.tolist()) != validation.indices
    ):
        raise ValueError("Cache must match the defined source partition and ordered validation IDs")
    return logits, labels


def fit_calibrator(
    method: Method,
    *,
    validation: ValidationSplit,
    clean: ValidationCache | None = None,
    adversarial: ValidationCache | None = None,
    adversarial_weight: float = 1.0,
) -> Calibrator:
    """Fit on validation data only, pairing clean and PGD-10 caches by ID in mixed fits."""
    if method not in ("clean_ts", "adv_ts", "mix_ts", *_FEATURES):
        raise ValueError(f"Unsupported calibration method: {method}")
    if not math.isfinite(adversarial_weight) or adversarial_weight <= 0:
        raise ValueError("adversarial_weight must be finite and positive")
    required = {"clean": method != "adv_ts", "pgd10": method != "clean_ts"}
    domains = []
    caches = []
    for domain, cache in (("clean", clean), ("pgd10", adversarial)):
        if required[domain]:
            if cache is None:
                raise ValueError(f"Missing {domain} validation cache")
            domains.append(_validation_tensors(cache, domain, validation))
            caches.append(cache)
        elif cache is not None:
            raise ValueError(f"{method} does not fit on the {domain} domain")

    if len(domains) == 2:
        left, right = domains
        if left[0].shape != right[0].shape or not torch.equal(left[1], right[1]):
            raise ValueError("Mixed fitting requires identical class counts and paired validation labels")

    features = mean = scale = None
    names = _FEATURES.get(method, ())
    if names:
        raw = [_features(values[0], cache.instability, names) for values, cache in zip(domains, caches)]
        pooled = torch.cat(raw, dim=0)
        mean = pooled.mean(dim=0)
        scale = pooled.std(dim=0, correction=0).clamp_min(1e-8)
        features = [(value - mean) / scale for value in raw]

    coefficients = torch.zeros(1 + len(names), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficients], max_iter=80, line_search_fn="strong_wolfe")
    clean_weight = 1.0 / (1.0 + adversarial_weight)
    adv_weight = adversarial_weight / (1.0 + adversarial_weight)
    centered = [(logits - logits.amax(dim=1, keepdim=True), labels) for logits, labels in domains]

    def closure() -> Tensor:
        optimizer.zero_grad()
        losses = []
        for index, (logits, labels) in enumerate(centered):
            raw = coefficients[0].expand(len(logits))
            if features is not None:
                raw = raw + features[index] @ coefficients[1:]
            temperature = _log_temperature(raw).exp()
            losses.append(F.cross_entropy(logits / temperature[:, None], labels))
        loss = losses[0] if len(losses) == 1 else clean_weight * losses[0] + adv_weight * losses[1]
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(coefficients).all():
        raise RuntimeError("Temperature fitting did not produce finite coefficients")
    return Calibrator(coefficients.detach(), mean, scale, names)


def calibration_metrics(logits: Tensor, labels: Tensor, bins: int = 15) -> dict[str, float]:
    """ECE, signed gap, NLL, Brier and AURC for [N,C] logits and [N] int64 labels."""
    values = _logits(logits)
    labels = _labels(labels, values)
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    probabilities = values.softmax(dim=1)
    predictions = values.argmax(dim=1)
    confidence = probabilities.gather(1, predictions[:, None]).squeeze(1)
    correct = (predictions == labels).to(torch.float64)
    bucket = (confidence * bins).long().clamp_max(bins - 1)
    residual = confidence - correct
    ece = torch.zeros(bins, dtype=torch.float64).index_add_(0, bucket, residual).abs().sum()
    one_hot = F.one_hot(labels, num_classes=values.shape[1])

    order = confidence.argsort(descending=True)
    _, counts = confidence[order].unique_consecutive(return_counts=True)
    errors = (1.0 - correct[order]).cumsum(dim=0)
    errors_at_group_ends = errors[counts.cumsum(dim=0) - 1]
    group_errors = torch.diff(errors_at_group_ends, prepend=errors.new_zeros(1))
    # Expected prefix risk under uniform random ordering within exact confidence ties.
    expected_errors = (group_errors / counts).repeat_interleave(counts).cumsum(dim=0)
    coverage_counts = torch.arange(1, len(values) + 1, dtype=torch.float64)
    return {
        "accuracy": correct.mean().item(),
        "confidence": confidence.mean().item(),
        "signed_gap": residual.mean().item(),
        "ece": (ece / len(values)).item(),
        "nll": F.cross_entropy(values, labels).item(),
        "brier": (probabilities - one_hot).square().sum(dim=1).mean().item(),
        "aurc": (expected_errors / coverage_counts).mean().item(),
    }
