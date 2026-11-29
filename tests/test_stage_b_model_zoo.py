import sys
import types

import pytest
import torch
from torch import nn

from adv_platform.attacks import PGD
from adv_platform.models.normalization import NormalizedModel
from adv_platform.models.resnet_cifar import build_model, resnet18_cifar
from adv_platform.models.robustbench_adapter import load_robustbench_model


@pytest.mark.parametrize(("architecture", "activation"), [
    ("preact_resnet18_cifar", "relu"), ("preact_resnet18_cifar", "silu"),
    ("wideresnet28_10_cifar", "relu"), ("wideresnet28_10_cifar", "silu"),
])
def test_new_model_shape_gradient_and_stem(architecture, activation):
    model = build_model(architecture, activation=activation).eval()
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    logits = model(x)
    assert isinstance(model, NormalizedModel)
    assert logits.shape == (2, 10)
    assert torch.autograd.grad(logits.sum(), x)[0].isfinite().all()
    stem = model.backbone.conv1
    assert stem.kernel_size == (3, 3) and stem.stride == (1, 1) and stem.bias is None
    assert not any(isinstance(layer, nn.MaxPool2d) for layer in model.modules())


def test_small_wrn_pgd_and_legacy_state_keys():
    plain = build_model("resnet18_cifar", normalized=False)
    assert list(plain.state_dict()) == list(resnet18_cifar().state_dict())
    model = build_model("wideresnet_cifar", depth=10, widen_factor=1).eval()
    x = torch.rand(2, 3, 32, 32)
    adv = PGD(0.1, 0.05, steps=2)(model, x, torch.tensor([0, 1]))
    assert (adv - x).abs().max() <= 0.100001
    assert model.to(dtype=torch.float64).mean.dtype == torch.float64
    with pytest.raises(ValueError, match="depth"):
        build_model("wideresnet_cifar", depth=12)


def test_robustbench_raw_pixels_and_parameter_forwarding(monkeypatch, tmp_path):
    received = {}

    class Original(nn.Module):
        def forward(self, x):
            received["x"] = x
            return x.mean((1, 2, 3))[:, None].expand(-1, 10)

    stub = types.ModuleType("robustbench.utils")

    def load_model(**kwargs):
        received.update(kwargs)
        return Original()

    stub.load_model = load_model
    monkeypatch.setitem(sys.modules, "robustbench.utils", stub)
    wrapped = load_robustbench_model("Example", threat_model="L2", model_dir=tmp_path)
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    assert torch.autograd.grad(wrapped(x).sum(), x)[0].gt(0).all()
    assert received["x"] is x and received["threat_model"] == "L2"
    assert received["model_name"] == "Example" and received["model_dir"] == tmp_path
    assert not wrapped.training and not isinstance(wrapped, NormalizedModel)
    with pytest.raises(ValueError, match="float32"):
        wrapped(x.double())


def test_robustbench_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "robustbench.utils", None)
    with pytest.raises(ImportError, match="requirements-robustbench"):
        load_robustbench_model("Example")
