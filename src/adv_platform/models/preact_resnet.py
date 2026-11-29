"""Pre-activation ResNet-18 for CIFAR images."""

from typing import Literal

from torch import Tensor, nn

Activation = Literal["relu", "silu"]


def activation_layer(name: Activation) -> nn.Module:
    """Construct a non-inplace activation for both local CIFAR backbones."""
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError("activation must be 'relu' or 'silu'")


class _PreActBlock(nn.Module):
    def __init__(self, source: int, target: int, stride: int, activation: Activation) -> None:
        super().__init__()
        self.prepare = nn.Sequential(nn.BatchNorm2d(source), activation_layer(activation))
        self.conv1 = nn.Conv2d(source, target, 3, stride=stride, padding=1, bias=False)
        self.second = nn.Sequential(
            nn.BatchNorm2d(target), activation_layer(activation),
            nn.Conv2d(target, target, 3, padding=1, bias=False),
        )
        self.projection = (
            nn.Conv2d(source, target, 1, stride=stride, bias=False)
            if stride != 1 or source != target else None
        )

    def forward(self, x: Tensor) -> Tensor:
        prepared = self.prepare(x)
        shortcut = x if self.projection is None else self.projection(prepared)
        return self.second(self.conv1(prepared)) + shortcut


class PreActResNet18(nn.Module):
    """Map normalized [B, 3, 32, 32] pixels to [B, num_classes] logits."""

    def __init__(self, num_classes: int = 10, activation: Activation = "relu") -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        stages = []
        for source, target, stride in ((64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)):
            stages.extend((
                _PreActBlock(source, target, stride, activation),
                _PreActBlock(target, target, 1, activation),
            ))
        self.residual = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.BatchNorm2d(512), activation_layer(activation), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1), nn.Linear(512, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return logits from normalized floating-point CIFAR input."""
        return self.head(self.residual(self.conv1(x)))
