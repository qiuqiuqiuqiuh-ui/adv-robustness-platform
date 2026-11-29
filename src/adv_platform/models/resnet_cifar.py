"""ResNet classifiers for 32×32 RGB inputs."""

from torch import nn
from torchvision.models import ResNet, resnet18

from adv_platform.models.normalization import NormalizedModel
from adv_platform.models.preact_resnet import PreActResNet18
from adv_platform.models.wideresnet import WideResNet

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def resnet18_cifar(num_classes: int = 10) -> ResNet:
    """Build an untrained backbone mapping [B, 3, 32, 32] floats to [B, num_classes]."""
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    backbone = resnet18(weights=None, num_classes=num_classes)
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
    backbone.maxpool = nn.Identity()
    return backbone


def build_model(
    name: str, num_classes: int = 10, normalized: bool = True, **model_options: object,
) -> nn.Module:
    """Create a local CIFAR backbone with optional model-side input normalization."""
    if name == "resnet18_cifar":
        if model_options:
            raise TypeError("resnet18_cifar does not accept extra model options")
        backbone = resnet18_cifar(num_classes)
    elif name == "preact_resnet18_cifar":
        backbone = PreActResNet18(num_classes, **model_options)
    elif name == "wideresnet28_10_cifar":
        backbone = WideResNet(num_classes, depth=28, widen_factor=10, **model_options)
    elif name == "wideresnet_cifar":
        backbone = WideResNet(num_classes, **model_options)
    else:
        raise ValueError(f"Unsupported model: {name!r}")
    if normalized:
        return NormalizedModel(backbone, CIFAR10_MEAN, CIFAR10_STD)
    return backbone
