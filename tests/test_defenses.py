import json
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks.base import BaseAttack
from adv_platform.defenses import training
from adv_platform.defenses.trainers import Trainer, trades_kl
from adv_platform.models.normalization import NormalizedModel
from adv_platform.utils.checkpoint import load_checkpoint


class MockProbe(BaseAttack):
    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        assert not model.training
        assert not any(parameter.requires_grad for parameter in model.parameters())
        return x.detach()


class ModeRecorder(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(4, 2))
        self.modes = []

    def forward(self, images: Tensor) -> Tensor:
        self.modes.append((self.training, self[1].training, torch.is_grad_enabled()))
        return super().forward(images)


def _loaders():
    generator = torch.Generator().manual_seed(47)
    images = torch.rand((16, 3, 32, 32), generator=generator)
    labels = torch.arange(16) % 2
    return (
        DataLoader(TensorDataset(images[:12], labels[:12]), batch_size=4),
        DataLoader(TensorDataset(images[12:], labels[12:]), batch_size=4),
    )


@pytest.mark.parametrize("method", ["erm", "pgd_at", "trades"])
def test_trainer_updates_parameters_with_correct_batchnorm_modes(method: str) -> None:
    torch.manual_seed(44)
    backbone = ModeRecorder()
    model = NormalizedModel(backbone, (0.5,) * 3, (0.25,) * 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1], gamma=0.5)
    train, val = _loaders()
    config = {
        "seed": 5, "training": {
            "method": method, "beta": 6, "use_amp": True, "clip_grad": 1,
            "attack": {"eps": 8 / 255, "alpha": 2 / 255, "steps": 2},
        },
    }
    trainer = Trainer(
        model, train, val, optimizer, scheduler, config, validation_attack=MockProbe(),
        training_attack=MockProbe() if method == "pgd_at" else None,
    )
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    for epoch in range(2):
        metrics = trainer.train_epoch(epoch)
        assert all(math.isfinite(value) for value in metrics.values())
        assert 0 <= metrics["val_robust_acc"] <= metrics["val_clean_acc"] <= 1
    assert scheduler.last_epoch == 2
    assert trainer.scaler is None
    assert any(not torch.equal(saved, trained) for saved, trained in zip(initial, model.parameters()))
    assert any(mode == (True, True, True) for mode in backbone.modes)
    assert any(mode == (False, False, False) for mode in backbone.modes)
    assert all(training == batchnorm for training, batchnorm, _ in backbone.modes)
    if method == "trades":
        assert (False, False, True) in backbone.modes
        assert backbone[1].num_batches_tracked.item() == 12
    else:
        assert backbone[1].num_batches_tracked.item() == 6


def test_trades_kl_has_the_expected_orientation() -> None:
    clean = torch.tensor([[1., -2., 0.5]])
    adversarial = torch.tensor([[-0.4, 2., 0.1]])
    assert trades_kl(clean, clean).abs() < 1e-6
    expected = (clean.softmax(1) * (clean.log_softmax(1) - adversarial.log_softmax(1))).sum()
    torch.testing.assert_close(trades_kl(adversarial, clean), expected)
    assert trades_kl(adversarial, clean) > 0


def test_validation_robust_accuracy_selects_checkpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(training, "build_cifar10_train_val_loaders", lambda *a, **k: _loaders())
    monkeypatch.setattr(
        training, "build_model",
        lambda **k: NormalizedModel(ModeRecorder(), (0.5,) * 3, (0.25,) * 3),
    )
    results = iter([
        dict(train_loss=2.0, train_acc=.2, val_clean_acc=.8, val_robust_acc=.6),
        dict(train_loss=1.0, train_acc=.5, val_clean_acc=.9, val_robust_acc=.4),
    ])
    monkeypatch.setattr(Trainer, "train_epoch", lambda self, epoch: next(results))
    config = {
        "seed": 11, "device": "cpu", "resume": None,
        "paths": {key: str(tmp_path) for key in ("data_dir", "checkpoint_dir", "log_dir")},
        "data": {}, "model": {}, "optimizer": {"lr": .1},
        "training": {"method": "erm", "epochs": 2},
    }
    training.run_training(config, attack_factory=lambda cfg: MockProbe())
    winner = load_checkpoint(tmp_path / "best_robust.pt")
    latest = load_checkpoint(tmp_path / "latest.pt")
    assert winner["epoch"] == 0 and latest["epoch"] == 1
    assert winner["best_robust_acc"] == latest["best_robust_acc"] == .6
    records = [
        json.loads(line)
        for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["val_robust_acc"] for record in records] == [.6, .4]
