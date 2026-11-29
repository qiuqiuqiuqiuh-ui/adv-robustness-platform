"""Optional, pixel-space adapter for verified RobustBench CIFAR-10 models."""

from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn

ROBUSTBENCH_REVISION = "78fcc9e48a07a861268f295a777b975f25155964"


class _PixelModel(nn.Module):
    """Pass through raw [B, 3, 32, 32] float32 pixels without project normalization."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        """Keep input gradients available and validate the [B,10] logits contract."""
        if x.dtype != torch.float32 or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError("RobustBench CIFAR-10 requires float32 [B,3,32,32] pixels")
        logits = self.model(x)
        if logits.shape != (len(x), 10) or not logits.is_floating_point():
            raise ValueError("Expected floating-point RobustBench CIFAR-10 [B,10] logits")
        return logits


def load_robustbench_model(
    model_name: str, *, dataset: Literal["cifar10"] = "cifar10",
    threat_model: Literal["Linf", "L2"] = "Linf", model_dir: str | Path | None = None,
) -> nn.Module:
    """Load an upstream CIFAR-10 model that consumes raw [0,1] pixels.

    Before benchmarking a new entry, verify that the pinned upstream entry uses
    the same preprocessing and input-label convention as the official test data.
    """
    if not model_name or dataset != "cifar10" or threat_model not in ("Linf", "L2"):
        raise ValueError("Specify a RobustBench CIFAR-10 model and a Linf or L2 threat model")
    try:
        from robustbench.utils import load_model
    except ImportError as exc:
        raise ImportError("Install requirements-robustbench.txt for external evaluation") from exc
    options = {} if model_dir is None else {"model_dir": model_dir}
    model = load_model(model_name=model_name, dataset=dataset, threat_model=threat_model, **options)
    return _PixelModel(model).eval()
