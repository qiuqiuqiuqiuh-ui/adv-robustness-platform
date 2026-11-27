import pytest
import torch
from torch import nn

from adv_platform.models.normalization import NormalizedModel
from adv_platform.models.resnet_cifar import build_model


def test_cifar_resnet_stem_and_forward_shape() -> None:
    model = build_model("resnet18_cifar", num_classes=7, normalized=False).eval()
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.conv1.padding == (1, 1)
    assert model.conv1.bias is None
    assert isinstance(model.maxpool, nn.Identity)
    with torch.inference_mode():
        assert model(torch.rand(2, 3, 32, 32)).shape == (2, 7)


def test_normalization_uses_persistent_buffers_and_tracks_dtype_and_device() -> None:
    model = NormalizedModel(nn.Identity(), (0.25, 0.5), (0.5, 0.25))
    assert set(dict(model.named_buffers())) == {"mean", "std"}
    assert set(model.state_dict()) == {"mean", "std"}
    model.to(device="cpu", dtype=torch.float64)
    pixels = torch.tensor([[[[0.75]], [[0.75]]]], dtype=torch.float64)
    assert model.mean.device == model.std.device == pixels.device
    assert model.mean.dtype == model.std.dtype == pixels.dtype
    torch.testing.assert_close(model(pixels), torch.ones_like(pixels))
    moved = model.to(device="meta")
    assert moved.mean.is_meta and moved.std.is_meta


def test_invalid_standard_deviation_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        NormalizedModel(nn.Identity(), (0.0,), (0.0,))
