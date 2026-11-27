"""Optional adapter for the upstream AutoAttack evaluation library."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from adv_platform.attacks.base import BaseAttack
from adv_platform.attacks.gradient import Norm, _validate_batch, _validate_settings


class AutoAttackWrapper(BaseAttack):
    """Run the upstream standard or explicitly configured custom evaluation."""

    def __init__(
        self,
        eps: float,
        norm: Norm = "Linf",
        version: str = "standard",
        batch_size: int = 128,
        attacks: Sequence[str] | None = None,
        seed: int | None = None,
    ) -> None:
        _validate_settings(norm, eps)
        if version not in ("standard", "custom"):
            raise ValueError("AutoAttack version must be 'standard' or 'custom'")
        if version == "custom" and (not attacks or isinstance(attacks, str)):
            raise ValueError("Specify a nonempty attacks list in custom mode")
        if version == "standard" and attacks is not None:
            raise ValueError("A custom attacks list requires version='custom'")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.eps = eps
        self.norm = norm
        self.version = version
        self.batch_size = batch_size
        self.attacks = list(attacks) if attacks is not None else None
        self.seed = seed

    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        """Run AutoAttack on float32 [B,C,H,W] pixels and int64 [B] labels."""
        _validate_batch(x, y)
        if x.dtype != torch.float32:
            raise ValueError("AutoAttack evaluation requires float32 pixels and model")
        if self.eps == 0:
            return x.detach().clone()
        try:
            from autoattack import AutoAttack
        except ImportError as exc:
            raise ImportError(
                "Install optional AutoAttack from https://github.com/fra31/auto-attack "
                "to run this evaluation"
            ) from exc

        with self.attack_context(model), torch.autocast(device_type=x.device.type, enabled=False):
            evaluator = AutoAttack(
                model, norm=self.norm, eps=self.eps, version=self.version,
                device=x.device, seed=self.seed, verbose=False,
            )
            if self.attacks is not None:
                evaluator.attacks_to_run = self.attacks.copy()
            output = evaluator.run_standard_evaluation(x.detach(), y, bs=self.batch_size)
        if output.shape != x.shape or output.dtype != x.dtype or output.device != x.device:
            raise RuntimeError("AutoAttack returned a tensor inconsistent with the input")
        difference = (output.detach() - x.detach()).flatten(1)
        p = torch.inf if self.norm == "Linf" else 2
        distance = torch.linalg.vector_norm(difference, ord=p, dim=1)
        tolerance = 1e-6 if self.norm == "Linf" else 1e-5
        if not torch.all((output >= 0) & (output <= 1)) or torch.any(distance > self.eps + tolerance):
            raise RuntimeError("AutoAttack returned pixels outside the domain or norm budget")
        return output.detach()
