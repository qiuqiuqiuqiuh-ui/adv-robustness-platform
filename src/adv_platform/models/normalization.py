"""Model-side channel-wise normalization."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class NormalizedModel(nn.Module):
    """Wrap a classifier that expects channel-normalized input."""

    def __init__(self, backbone: nn.Module, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        mean_tensor = torch.as_tensor(mean, dtype=torch.float32)
        std_tensor = torch.as_tensor(std, dtype=torch.float32)
        if mean_tensor.ndim != 1 or mean_tensor.numel() == 0 or mean_tensor.shape != std_tensor.shape:
            raise ValueError("mean and std must be nonempty vectors with matching lengths")
        if not torch.isfinite(mean_tensor).all() or not torch.isfinite(std_tensor).all():
            raise ValueError("mean and std must be finite")
        if (std_tensor <= 0).any():
            raise ValueError("std must be strictly positive")

        self.backbone = backbone
        self.register_buffer("mean", mean_tensor.view(1, -1, 1, 1))
        self.register_buffer("std", std_tensor.view(1, -1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        """Map floating-point [B, C, H, W] pixels in [0, 1] to backbone outputs."""
        if x.ndim != 4 or x.shape[1] != self.mean.shape[1] or not x.is_floating_point():
            raise ValueError("x must be floating point with shape [B, C, H, W] and matching C")
        return self.backbone((x - self.mean) / self.std)
