import pytest
import torch
from torch import Tensor, nn

from adv_platform.attacks.base import BaseAttack


class IdentityProbe(BaseAttack):
    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        with self.attack_context(model):
            return x.detach()


def test_attack_contract_preserves_modes_and_gradients() -> None:
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    model.train()
    model[1].eval()
    model[1].bias.requires_grad_(False)
    parameters = list(model.parameters())
    parameters[0].grad = torch.ones_like(parameters[0])
    baseline_grad = parameters[0].grad
    baseline_modes = [module.training for module in model.modules()]
    baseline_requires_grad = [parameter.requires_grad for parameter in parameters]
    baseline_running_mean = model[1].running_mean.clone()

    with torch.no_grad(), BaseAttack.attack_context(model):
        assert torch.is_grad_enabled()
        assert all(not module.training for module in model.modules())
        assert all(not parameter.requires_grad for parameter in parameters)
        values = torch.ones((2, 2), requires_grad=True)
        assert torch.autograd.grad(model(values).sum(), values)[0].shape == (2, 2)

    assert [module.training for module in model.modules()] == baseline_modes
    assert [parameter.requires_grad for parameter in parameters] == baseline_requires_grad
    assert parameters[0].grad is baseline_grad
    assert all(parameter.grad is None for parameter in parameters[1:])
    torch.testing.assert_close(model[1].running_mean, baseline_running_mean)
    images = torch.rand(2, 3, 32, 32, requires_grad=True)
    output = IdentityProbe()(model, images, torch.tensor([0, 1]))
    assert not output.requires_grad
    torch.testing.assert_close(output, images)


def test_attack_context_restores_state_after_failure() -> None:
    model = nn.Linear(2, 2).train()
    with pytest.raises(RuntimeError, match="probe interrupted"), BaseAttack.attack_context(model):
        raise RuntimeError("probe interrupted")
    assert model.training
    assert all(parameter.requires_grad for parameter in model.parameters())
