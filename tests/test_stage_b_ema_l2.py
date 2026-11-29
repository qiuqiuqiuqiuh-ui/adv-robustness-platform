import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.defenses import training
from adv_platform.defenses.ema import ModelEMA
from adv_platform.defenses.trainers import Trainer
from adv_platform.models.normalization import NormalizedModel
from adv_platform.utils.checkpoint import load_checkpoint
from adv_platform.utils.config import load_config
from adv_platform.utils.resume import CheckpointManager


def _model():
    return NormalizedModel(
        nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)),
        (0.5,) * 3, (0.25,) * 3,
    )


def _loaders(_, *, seed):
    x = torch.linspace(0, 1, 8 * 3 * 4 * 4).reshape(8, 3, 4, 4)
    y = torch.arange(len(x)) % 2
    return (
        DataLoader(TensorDataset(x, y), batch_size=2, shuffle=True,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(TensorDataset(x, y), batch_size=4,
                   generator=torch.Generator().manual_seed(seed + 1)),
    )


def _config(directory):
    return {
        "seed": 5, "device": "cpu", "resume": "auto", "data": {}, "model": {},
        "paths": {"checkpoint_dir": str(directory), "log_dir": str(directory), "data_dir": "stub"},
        "optimizer": {"name": "sgd", "lr": 0.08, "momentum": 0.9},
        "scheduler": {"name": "cosine"},
        "training": {"method": "pgd_at", "use_amp": False, "epochs": 3,
                     "ema": {"enabled": True, "decay": 0.7, "warmup": False},
                     "attack": {"name": "pgd", "eps": 0.1, "alpha": 0.04, "steps": 2}},
        "evaluation": {"validation_attack": {"name": "pgd", "eps": 0.1, "alpha": 0.04, "steps": 2}},
    }


def test_ema_parameters_and_buffers():
    model = _model()
    ema = ModelEMA(model, decay=0.8, warmup=False)
    original = [p.detach().clone() for p in ema.module.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
        model.backbone[0].running_var.fill_(2)
        model.backbone[0].num_batches_tracked.fill_(9)
    ema.update(model)
    assert ema.num_updates == 1 and not ema.module.training
    for old, shadow in zip(original, ema.module.parameters()):
        torch.testing.assert_close(shadow, old + 0.2)
        assert not shadow.requires_grad
    for shadow, current in zip(ema.module.buffers(), model.buffers()):
        torch.testing.assert_close(shadow, current, atol=0, rtol=0)


@pytest.mark.parametrize(("new_scale", "expected_updates"), [(4, 0), (8, 1), (16, 1)])
def test_ema_ignores_skipped_amp_steps(new_scale, expected_updates):
    class Scaler:
        value = 8

        def get_scale(self):
            return self.value

        @staticmethod
        def scale(loss):
            return loss

        @staticmethod
        def step(optimizer):
            if expected_updates:
                optimizer.step()

        def update(self):
            self.value = new_scale

    model = _model()
    train, val = _loaders(None, seed=5)
    trainer = Trainer(model, train, val, torch.optim.SGD(model.parameters(), lr=0.1), None,
                      {"seed": 5, "training": {"method": "erm", "ema": {"enabled": True}}})
    trainer.scaler = Scaler()
    batch = next(iter(train))
    before = deepcopy(trainer.ema.module.state_dict())
    trainer._train_batch(*batch)
    assert trainer.ema.num_updates == expected_updates
    if not expected_updates:
        torch.testing.assert_close(trainer.ema.module.state_dict(), before, rtol=0, atol=0)


def test_ema_and_cosine_survive_segmentation(monkeypatch, tmp_path):
    monkeypatch.setattr(training, "build_model", lambda **_: _model())
    monkeypatch.setattr(training, "build_cifar10_train_val_loaders", _loaders)
    segment_dir = tmp_path / "segment"
    segmented = _config(segment_dir)
    segmented["training"]["stop_after_epoch"] = 1
    training.run_training(segmented)
    assert load_checkpoint(segment_dir / "latest.pt")["epoch"] == 0
    segmented["training"]["stop_after_epoch"] = 3
    training.run_training(segmented)
    with pytest.raises(ValueError, match="must advance"):
        training.run_training(segmented)
    continuous_dir = tmp_path / "full run"
    training.run_training(_config(continuous_dir))
    resumed = load_checkpoint(segment_dir / "latest.pt")
    continuous = load_checkpoint(continuous_dir / "latest.pt")
    assert resumed["epoch"] == continuous["epoch"] == 2
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "ema_state_dict"):
        torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)
    winner = load_checkpoint(segment_dir / "best_robust.pt")
    assert winner["metadata"]["ema_weights_exported"]
    torch.testing.assert_close(winner["model_state_dict"], winner["ema_state_dict"]["module_state_dict"],
                               rtol=0, atol=0)
    assert "training_model_state_dict" not in resumed
    log = (segment_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["epoch"] for line in log] == [0, 1, 2]

    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3)
    ema = ModelEMA(model, decay=0.7, warmup=False)
    restored = CheckpointManager(segment_dir).restore(
        segment_dir / "best_robust.pt", model, optimizer, scheduler, ema=ema,
    )
    assert restored.start_epoch == winner["epoch"] + 1
    torch.testing.assert_close(model.state_dict(), winner["training_model_state_dict"], rtol=0, atol=0)


def test_l2_trades_projection_and_zero_gradient():
    model = _model()
    train, val = _loaders(None, seed=7)
    config = {"seed": 7, "training": {"method": "trades", "use_amp": False, "beta": 6.0,
                                    "attack": {"norm": "L2", "eps": 0.5, "alpha": 0.125, "steps": 3}}}
    trainer = Trainer(model, train, val, torch.optim.SGD(model.parameters(), lr=0.1), None, config)
    x, labels = next(iter(train))
    result = trainer._trades_examples(x)
    assert not result.requires_grad
    assert ((result >= 0) & (result <= 1)).all()
    assert torch.linalg.vector_norm((result - x).flatten(1), dim=1).max() <= 0.50001
    before = model.backbone[-1].weight.detach().clone()
    trainer._train_batch(x, labels)
    assert not torch.equal(before, model.backbone[-1].weight)
    with torch.no_grad():
        model.backbone[-1].weight.zero_()
    assert torch.isfinite(trainer._trades_examples(x)).all()
    trainer.eps = 0
    torch.testing.assert_close(trainer._trades_examples(x), x, atol=0, rtol=0)


def test_l2_presets_use_explicit_validation_and_reject_linf(monkeypatch, tmp_path):
    monkeypatch.setattr(training, "build_model", lambda **_: _model())
    monkeypatch.setattr(training, "build_cifar10_train_val_loaders", _loaders)
    presets = Path(__file__).resolve().parents[1] / "configs/stage_b"
    assert len(list(presets.glob("train_*.yaml"))) == 7
    for method in ("pgd_at", "trades"):
        config = load_config(presets / f"train_{method}_l2.yaml")
        assert config["training"]["attack"]["norm"] == "L2"
        assert config["evaluation"]["validation_attack"]["norm"] == "L2"
    invalid = _config(tmp_path)
    invalid["training"]["attack"]["norm"] = "L2"
    with pytest.raises(ValueError, match="explicit L2 validation"):
        training.run_training(invalid)
