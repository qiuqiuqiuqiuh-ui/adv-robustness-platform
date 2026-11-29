"""WideResNet with CIFAR stem and configurable width and depth."""

from torch import Tensor, nn

from adv_platform.models.preact_resnet import Activation, activation_layer


class _WideBlock(nn.Module):
    def __init__(
        self, source: int, target: int, stride: int, activation: Activation, drop_rate: float,
    ) -> None:
        super().__init__()
        self.prepare = nn.Sequential(nn.BatchNorm2d(source), activation_layer(activation))
        self.conv1 = nn.Conv2d(source, target, 3, stride=stride, padding=1, bias=False)
        self.second = nn.Sequential(
            nn.BatchNorm2d(target), activation_layer(activation), nn.Dropout(drop_rate),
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


class WideResNet(nn.Module):
    """Map normalized [B, 3, 32, 32] pixels to [B, num_classes] logits."""

    def __init__(
        self, num_classes: int = 10, *, depth: int = 28, widen_factor: int = 10,
        activation: Activation = "relu", drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if type(depth) is not int or depth < 10 or (depth - 4) % 6:
            raise ValueError("WideResNet depth must be 6n + 4, with n >= 1")
        if type(widen_factor) is not int or widen_factor < 1:
            raise ValueError("WideResNet widen_factor must be a positive integer")
        if num_classes <= 0 or not 0 <= drop_rate < 1:
            raise ValueError("Expected positive num_classes and drop_rate in [0, 1)")
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        blocks = []
        previous = 16
        for width, stride in ((16, 1), (32, 2), (64, 2)):
            channels = width * widen_factor
            blocks.append(_WideBlock(previous, channels, stride, activation, drop_rate))
            for _ in range((depth - 4) // 6 - 1):
                blocks.append(_WideBlock(channels, channels, 1, activation, drop_rate))
            previous = channels
        self.residual = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.BatchNorm2d(previous), activation_layer(activation), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1), nn.Linear(previous, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return logits from normalized floating-point CIFAR input."""
        return self.head(self.residual(self.conv1(x)))
