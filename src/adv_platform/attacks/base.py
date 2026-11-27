"""Abstract interface and model-state guard for robustness evaluations."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


class BaseAttack(ABC):
    """A norm-constrained input transformation for a local image classifier."""

    @abstractmethod
    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        """Transform float [B, C, H, W] pixels using int64 [B] class labels.

        Return detached [0, 1] pixels with x's dtype, shape, and device. Use
        attack_context when the implementation needs model gradients with respect to x.
        """
        raise NotImplementedError

    def __call__(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        """Delegate to generate with the same image and label contract."""
        return self.generate(model, x, y)

    @staticmethod
    @contextmanager
    def attack_context(model: nn.Module) -> Iterator[None]:
        """Enable input gradients with frozen parameters and restore all model modes."""
        modes = [(module, module.training) for module in model.modules()]
        parameters = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
        try:
            model.eval()
            for parameter, _ in parameters:
                parameter.requires_grad_(False)
            with torch.enable_grad():
                yield
        finally:
            for parameter, requires_grad in parameters:
                parameter.requires_grad_(requires_grad)
            for module, training in modes:
                module.training = training
