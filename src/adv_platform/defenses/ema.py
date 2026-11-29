"""Exponential moving average of model parameters for validation and export."""

import math
from copy import deepcopy
from typing import Any

import torch
from torch import nn


class ModelEMA:
    """Maintain a detached evaluation model with explicitly copied buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True) -> None:
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("EMA decay must be finite and in [0, 1)")
        if type(warmup) is not bool:
            raise ValueError("EMA warmup must be a boolean")
        self.module = deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow parameters after a successful optimizer step."""
        self.num_updates += 1
        decay = self.decay
        if self.warmup:
            decay = min(decay, (1 + self.num_updates) / (10 + self.num_updates))
        for shadow, current in zip(self.module.parameters(), model.parameters(), strict=True):
            if shadow.is_floating_point():
                shadow.mul_(decay).add_(current.detach(), alpha=1 - decay)
            else:
                shadow.copy_(current)
        for shadow, current in zip(self.module.buffers(), model.buffers(), strict=True):
            shadow.copy_(current)

    def state_dict(self) -> dict[str, Any]:
        """Return tensors and primitives supported by weights-only loading."""
        return {
            "module_state_dict": self.module.state_dict(), "num_updates": self.num_updates,
            "decay": self.decay, "warmup": self.warmup,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the validation model and its warmup progress."""
        if state.get("decay") != self.decay or state.get("warmup") != self.warmup:
            raise ValueError("EMA checkpoint settings differ from the current run")
        updates = state.get("num_updates")
        if type(updates) is not int or updates < 0:
            raise ValueError("EMA checkpoint must record a nonnegative update count")
        self.module.load_state_dict(state["module_state_dict"])
        self.num_updates = updates
