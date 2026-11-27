"""Gradient-based robustness probes for offline image classifiers."""

import math
from itertools import chain
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from adv_platform.attacks.base import BaseAttack

Norm = Literal["Linf", "L2"]


def _validate_settings(norm: str, eps: float) -> None:
    if norm not in ("Linf", "L2"):
        raise ValueError("norm must be 'Linf' or 'L2'")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")


def _validate_batch(x: Tensor, y: Tensor) -> None:
    """Validate [B, C, H, W] floats, [B] int64 labels and the pixel range."""
    if x.ndim != 4 or x.numel() == 0 or not x.is_floating_point():
        raise ValueError("x must be a nonempty floating-point [B, C, H, W] tensor")
    if y.shape != (len(x),) or y.dtype != torch.long or y.device != x.device:
        raise ValueError("y must be a [B] int64 tensor on the same device as x")
    if not torch.all((x >= 0) & (x <= 1)):
        raise ValueError("x must contain finite pixels in [0, 1]")


def _dtype(model: nn.Module, x: Tensor) -> torch.dtype:
    return next(
        (p.dtype for p in chain(model.parameters(), model.buffers()) if p.is_floating_point()),
        x.dtype,
    )


def _loss(model: nn.Module, x: Tensor, y: Tensor, dtype: torch.dtype) -> Tensor:
    logits = model(x.to(dtype))
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(logits, y, reduction="none")


def _input_gradient(loss: Tensor, pixels: Tensor) -> Tensor:
    if loss.requires_grad:
        result, = torch.autograd.grad(loss.sum(), pixels, allow_unused=True)
        if result is not None:
            return result
    return torch.zeros_like(pixels)


def _l2(x: Tensor) -> Tensor:
    return torch.linalg.vector_norm(x.flatten(1), dim=1).reshape(-1, 1, 1, 1)


def _project(x: Tensor, delta: Tensor, eps: float, norm: Norm) -> Tensor:
    if norm == "Linf":
        delta = delta.clamp(-eps, eps)
    else:
        delta = delta * (eps / _l2(delta).clamp_min(1e-12)).clamp(max=1)
    return (x + delta).clamp(0, 1)


def _finish(pixels: Tensor, source: Tensor, eps: float, norm: Norm) -> Tensor:
    quantized = pixels.detach().to(source.dtype)
    original = source.to(pixels.dtype)
    distance = quantized.to(pixels.dtype) - original
    exceeds_bound = distance.abs() > eps if norm == "Linf" else _l2(distance) > eps
    quantized = torch.where(exceeds_bound, torch.nextafter(quantized, source), quantized)
    if not torch.all((quantized >= 0) & (quantized <= 1)):
        raise RuntimeError("Robustness probe produced nonfinite or out-of-range pixels")
    return quantized


def _working_pixels(x: Tensor) -> Tensor:
    return x.detach().float() if x.dtype in (torch.float16, torch.bfloat16) else x.detach()


class FGSM(BaseAttack):
    """Single-step fast gradient sign probe under an L-infinity budget."""

    def __init__(self, eps: float, targeted: bool = False) -> None:
        _validate_settings("Linf", eps)
        self.eps = eps
        self.targeted = targeted

    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        """Return detached pixels of x's shape/dtype. y is the target if targeted."""
        _validate_batch(x, y)
        if self.eps == 0:
            return x.detach().clone()
        origin = _working_pixels(x)
        dtype = _dtype(model, x)
        with self.attack_context(model), torch.autocast(device_type=x.device.type, enabled=False):
            pixels = origin.clone().requires_grad_(True)
            grad = _input_gradient(_loss(model, pixels, y, dtype), pixels)
        step = self.eps * grad.sign()
        if self.targeted:
            step = -step
        return _finish(_project(origin, step, self.eps, "Linf"), x.detach(), self.eps, "Linf")


class PGD(BaseAttack):
    """Projected gradient evaluation with per-sample selection across restarts."""

    def __init__(
        self,
        eps: float,
        alpha: float,
        steps: int,
        norm: Norm = "Linf",
        random_start: bool = True,
        restarts: int = 1,
    ) -> None:
        _validate_settings(norm, eps)
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if steps < 1 or restarts < 1:
            raise ValueError("steps and restarts must be positive")
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.norm = norm
        self.random_start = random_start
        self.restarts = restarts

    def _start(self, x: Tensor) -> Tensor:
        if not self.random_start:
            return x.clone()
        if self.norm == "Linf":
            delta = torch.empty_like(x).uniform_(-self.eps, self.eps)
        else:
            direction = torch.randn_like(x)
            radius = torch.rand((len(x), 1, 1, 1), dtype=x.dtype, device=x.device)
            delta = direction / _l2(direction).clamp_min(1e-12)
            delta = delta * (self.eps * radius.pow(1 / x[0].numel()))
        return _project(x, delta, self.eps, self.norm)

    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        """Return detached [B,C,H,W] pixels and consume int64 [B] true labels."""
        _validate_batch(x, y)
        if self.eps == 0:
            return x.detach().clone()
        origin = _working_pixels(x)
        dtype = _dtype(model, x)
        with self.attack_context(model), torch.autocast(device_type=x.device.type, enabled=False):
            best = x.detach().clone()
            with torch.no_grad():
                best_loss = _loss(model, origin, y, dtype)
            for _ in range(self.restarts):
                pixels = self._start(origin)
                for _ in range(self.steps):
                    pixels = pixels.detach().requires_grad_(True)
                    grad = _input_gradient(_loss(model, pixels, y, dtype), pixels)
                    if self.norm == "Linf":
                        direction = grad.sign()
                    else:
                        direction = grad / _l2(grad).clamp_min(1e-12)
                    with torch.no_grad():
                        pixels = _project(
                            origin, pixels - origin + self.alpha * direction, self.eps, self.norm
                        )
                with torch.no_grad():
                    candidate = _finish(pixels, x.detach(), self.eps, self.norm)
                    candidate_loss = _loss(model, candidate, y, dtype)
                    improved = candidate_loss > best_loss
                    best = torch.where(improved[:, None, None, None], candidate, best)
                    best_loss = torch.where(improved, candidate_loss, best_loss)
        return best
