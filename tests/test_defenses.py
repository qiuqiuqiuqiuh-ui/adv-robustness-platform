import json
import math
import runpy
import sys
from pathlib import Path

import pytest
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks import PGD, BaseAttack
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
        "training": {"method": "pgd_at", "epochs": 2, "attack": {}},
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


def test_near_neighbor_trades_kl_keeps_gradient() -> None:
    gen = torch.Generator().manual_seed(7)
    for _ in range(32):
        clean = torch.randn(8, 10, generator=gen)
        adv = (clean + 1e-4 * torch.randn(8, 10, generator=gen)).requires_grad_()
        old_unclamped = nn.functional.kl_div(
            adv.log_softmax(1), clean.softmax(1), reduction="batchmean"
        )
        if old_unclamped.item() < 0:
            break
    else:
        pytest.fail("The fixture did not exercise negative rounding of FP32 KL")

    expected = adv.detach().softmax(1) - clean.softmax(1)
    for reduction, scale in (("batchmean", len(clean)), ("sum", 1)):
        loss = trades_kl(adv, clean, reduction=reduction)
        gradient, = torch.autograd.grad(loss, adv)
        assert torch.count_nonzero(gradient) > 0
        torch.testing.assert_close(gradient, expected / scale, rtol=0.02, atol=1e-7 / scale)


def test_erm_selects_clean_winner_with_no_validation_attack(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(training, "build_cifar10_train_val_loaders", lambda *a, **k: _loaders())
    monkeypatch.setattr(
        training, "build_model",
        lambda **k: NormalizedModel(ModeRecorder(), (0.5,) * 3, (0.25,) * 3),
    )

    def unexpected_attack(_):
        pytest.fail("Default ERM constructed a validation attack")

    def improved_clean(self, epoch):
        assert self.validation_attack is None
        _, robust = self._validate()
        assert robust is None
        return dict(train_loss=.5, train_acc=.5, val_clean_acc=[.4, .9][epoch],
                    val_robust_acc=robust)

    monkeypatch.setattr(Trainer, "train_epoch", improved_clean)
    config = {
        "seed": 11, "device": "cpu", "resume": None,
        "paths": {key: str(tmp_path) for key in ("data_dir", "checkpoint_dir", "log_dir")},
        "data": {}, "model": {}, "optimizer": {"lr": .1},
        "training": {"method": "erm", "epochs": 2},
    }
    training.run_training(config, attack_factory=unexpected_attack)
    winner = load_checkpoint(tmp_path / "best_clean.pt")
    assert winner["epoch"] == 1 and winner["best_clean_acc"] == .9
    assert not (tmp_path / "best_robust.pt").exists()


def test_trades_zero_budget_does_not_call_model() -> None:
    backbone = ModeRecorder()
    model = NormalizedModel(backbone, (0.5,) * 3, (0.25,) * 3)
    train, val = _loaders()
    trainer = Trainer(
        model, train, val, torch.optim.SGD(model.parameters(), lr=.01), None,
        {"seed": 5, "training": {
            "method": "trades", "beta": 6, "attack": {"eps": 0, "alpha": .01, "steps": 2},
        }},
    )
    pixels, _ = next(iter(train))
    output = trainer._trades_examples(pixels.requires_grad_())
    assert torch.equal(output, pixels)
    assert not output.requires_grad and output.data_ptr() != pixels.data_ptr()
    assert backbone.modes == []


def test_nonfinite_non_amp_loss_stops_before_optimizer(monkeypatch) -> None:
    model = NormalizedModel(ModeRecorder(), (0.5,) * 3, (0.25,) * 3)
    train, val = _loaders()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    trainer = Trainer(
        model, train, val, optimizer, None,
        {"seed": 5, "training": {"method": "erm", "use_amp": False}},
    )
    monkeypatch.setattr(nn.functional, "cross_entropy", lambda logits, labels: logits.sum() * math.nan)
    monkeypatch.setattr(optimizer, "step", lambda: pytest.fail("Nonfinite loss reached step()"))
    with pytest.raises(RuntimeError, match="Nonfinite erm training loss"):
        trainer.train_epoch(0)


def test_train_cli_real_pgd_and_resume_match_uninterrupted(tmp_path: Path, monkeypatch) -> None:
    def loaders(data_dir, *, seed):
        train, val = _loaders()
        return (
            DataLoader(train.dataset, batch_size=4, shuffle=True,
                       generator=torch.Generator().manual_seed(seed)),
            DataLoader(val.dataset, batch_size=4,
                       generator=torch.Generator().manual_seed(seed + 1)),
        )

    monkeypatch.setattr(training, "build_cifar10_train_val_loaders", loaders)
    monkeypatch.setattr(
        training, "build_model",
        lambda **k: NormalizedModel(ModeRecorder(), (0.5,) * 3, (0.25,) * 3),
    )
    pgd_steps = []
    real_generate = PGD.generate

    def observed_generate(self, model, images, labels):
        assert not model.training
        output = real_generate(self, model, images, labels)
        assert (output - images).abs().max().item() <= self.eps + 1e-6
        pgd_steps.append(not torch.equal(output, images))
        return output

    monkeypatch.setattr(PGD, "generate", observed_generate)
    config = {
        "seed": 11, "device": "cpu", "data": {}, "model": {},
        "optimizer": {"name": "sgd", "lr": .08, "momentum": .9},
        "scheduler": {"name": "multistep", "milestones": [1], "gamma": .5},
        "training": {
            "method": "pgd_at", "use_amp": False,
            "attack": {"name": "pgd", "eps": .08, "alpha": .03, "steps": 2},
        },
        "evaluation": {"validation_attack": {
            "name": "pgd", "eps": .08, "alpha": .03, "steps": 2,
        }},
    }

    def run(directory, epochs):
        directory.mkdir(exist_ok=True)
        config["training"]["epochs"] = epochs
        cfg_path = directory / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [
            "scripts/train.py", "--config", str(cfg_path), "--resume", "auto",
            "--checkpoint-dir", str(directory), "--log-dir", str(directory),
        ])
        runpy.run_path("scripts/train.py", run_name="__main__")
        return load_checkpoint(directory / "latest.pt")

    split = tmp_path / "resumed run"
    assert run(split, 1)["epoch"] == 0
    resumed = run(split, 2)
    continuous = run(tmp_path / "continuous run", 2)
    assert load_checkpoint(split / "latest_prev.pt")["epoch"] == 0
    assert (split / "best_robust.pt").is_file()
    assert resumed["epoch"] == continuous["epoch"] == 1
    assert resumed["scheduler_state_dict"] == continuous["scheduler_state_dict"]
    for key in ("model_state_dict", "optimizer_state_dict", "loader_rng_state"):
        torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)
    records = [json.loads(line) for line in (split / "train.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in records] == [0, 1]
    assert len(pgd_steps) == 16 and any(pgd_steps)
