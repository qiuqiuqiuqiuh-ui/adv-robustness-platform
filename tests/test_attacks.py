import sys
from types import ModuleType

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from adv_platform.attacks import FGSM, PGD, AutoAttackWrapper, build_attack


class ToyClassifier(nn.Module):
    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        score = pixels.flatten(1).mean(dim=1) - 0.5
        return torch.stack((-score, score), dim=1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("name,norm", [("fgsm", "Linf"), ("pgd", "Linf"), ("pgd", "L2")])
def test_probes_respect_norm_pixels_and_dtype(name, norm, dtype) -> None:
    torch.manual_seed(7)
    pixels = torch.rand(3, 3, 4, 4).to(dtype).requires_grad_()
    labels = torch.tensor([0, 1, 0])
    eps = 8 / 255
    cfg = {"name": name, "eps": eps}
    if name == "pgd":
        cfg.update(alpha=eps / 3, steps=4, norm=norm, restarts=2)
    result = build_attack(cfg)(ToyClassifier(), pixels, labels)
    assert cfg["name"] == name
    assert result.shape == pixels.shape and result.dtype == dtype
    assert result.device == pixels.device and not result.requires_grad
    assert torch.all((0 <= result) & (result <= 1))
    perturbation = (result.double() - pixels.detach().double()).flatten(1)
    p = torch.inf if norm == "Linf" else 2
    assert torch.all(torch.linalg.vector_norm(perturbation, ord=p, dim=1) <= eps + 1e-6)


def test_losses_and_target_direction_on_fixed_classifier() -> None:
    model = ToyClassifier()
    images = torch.full((2, 3, 4, 4), 0.5)
    labels = torch.tensor([0, 1])
    clean_loss = F.cross_entropy(model(images), labels)
    fast = FGSM(0.1)(model, images, labels)
    iterated = PGD(0.1, 0.02, 10, random_start=False)(model, images, labels)
    targeted = FGSM(0.1, targeted=True)(model, images, labels)
    assert F.cross_entropy(model(fast), labels) > clean_loss
    assert F.cross_entropy(model(iterated), labels) >= F.cross_entropy(model(fast), labels)
    assert F.cross_entropy(model(targeted), labels) < clean_loss


def test_zero_gradient_and_epsilon() -> None:
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 2))
    nn.init.zeros_(model[1].weight)
    images = torch.rand(3, 3, 2, 2)
    labels = torch.tensor([0, 1, 0])
    output = PGD(0.1, 0.02, 4, norm="L2", random_start=False)(model, images, labels)
    torch.testing.assert_close(output, images)
    torch.testing.assert_close(PGD(0, 0.02, 1)(model, images, labels), images)


def test_restarts_select_independent_per_sample_maximum() -> None:
    model = ToyClassifier()
    images = torch.full((2, 3, 4, 4), 0.5)
    labels = torch.tensor([0, 1])
    probe = PGD(0.1, 1e-6, 1, restarts=2)
    starts = iter([torch.full_like(images, 0.59), torch.full_like(images, 0.41)])
    probe._start = lambda x: next(starts)
    result = probe(model, images, labels)
    assert result[0].mean() > 0.58
    assert result[1].mean() < 0.42


def test_real_probe_preserves_batchnorm_buffers_modes_and_parameter_grads() -> None:
    model = nn.Sequential(nn.Flatten(), nn.BatchNorm1d(12), nn.Linear(12, 2)).train()
    model[2].eval()
    model[-1].bias.requires_grad_(False)
    model[-1].weight.grad = torch.full_like(model[-1].weight, 3)
    initial_grad = model[-1].weight.grad
    running_mean = model[1].running_mean.clone()
    modes = [layer.training for layer in model.modules()]
    with torch.no_grad():
        PGD(0.1, 0.05, 2)(model, torch.rand(4, 3, 2, 2), torch.zeros(4, dtype=torch.long))
    assert modes == [layer.training for layer in model.modules()]
    assert not model[-1].bias.requires_grad
    assert model[-1].weight.grad is initial_grad
    assert torch.all(initial_grad == 3)
    torch.testing.assert_close(model[1].running_mean, running_mean)


def test_optional_package_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "autoattack", None)
    with pytest.raises(ImportError, match="Install optional AutoAttack"):
        AutoAttackWrapper(0.1)(ToyClassifier(), torch.rand(2, 3, 2, 2), torch.tensor([0, 1]))


def test_autoattack_adapter_forwards_settings_and_validates_result(monkeypatch) -> None:
    observed = {}

    class StubAutoAttack:
        def __init__(self, model, **kwargs):
            assert not model.training
            observed.update(kwargs)

        def run_standard_evaluation(self, images, labels, *, bs):
            observed.update(bs=bs, attacks=self.attacks_to_run)
            return images if not observed.get("reject") else images + 2

    mock = ModuleType("autoattack")
    mock.AutoAttack = StubAutoAttack
    monkeypatch.setitem(sys.modules, "autoattack", mock)
    model = ToyClassifier().train()
    images = torch.rand(2, 3, 2, 2)
    labels = torch.tensor([0, 1])
    probe = AutoAttackWrapper(
        0.1, norm="L2", version="custom", batch_size=2, attacks=["apgd-ce"], seed=23
    )
    torch.testing.assert_close(probe(model, images, labels), images)
    assert observed == {
        "norm": "L2", "eps": 0.1, "version": "custom", "device": images.device,
        "seed": 23, "verbose": False, "bs": 2, "attacks": ["apgd-ce"],
    }
    assert model.training
    observed["reject"] = True
    with pytest.raises(RuntimeError, match="outside"):
        probe(model, images, labels)
    with pytest.raises(ValueError, match="finite pixels"):
        probe(model, images - 2, labels)
