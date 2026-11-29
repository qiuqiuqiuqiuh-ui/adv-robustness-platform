import csv
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks import build_attack
from adv_platform.evaluation.evaluator import Probe, evaluate_model
from adv_platform.evaluation.transfer import evaluate_transfer_matrix
from adv_platform.utils.checkpoint import save_checkpoint
from adv_platform.utils.seed import capture_rng_state


def _fixture():
    x = torch.linspace(0, 1, 24).reshape(6, 1, 2, 2)
    y = torch.zeros(6, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    models = {}
    for name, bias in (("clean", 2), ("robust", 1), ("wrong", -2)):
        head = nn.Linear(4, 2)
        with torch.no_grad():
            head.weight[0].fill_(0.1)
            head.weight[1].fill_(-0.1)
            head.bias.copy_(torch.tensor([bias, -bias], dtype=torch.float32))
        models[name] = nn.Sequential(nn.Flatten(), head)
    return models, loader


def test_transfer_pairing_and_diagonal():
    models, loader = _fixture()
    device = torch.device("cpu")
    model = models["clean"]
    model.train()
    model[-1].eval()
    model[-1].weight.grad = torch.ones_like(model[-1].weight)
    before = torch.random.get_rng_state()
    report = evaluate_transfer_matrix(models, loader, build_attack, device=device, eps=0.2,
                                      max_samples=5, seed=7)
    assert report["models"] == ["clean", "robust", "wrong"] and report["num_samples"] == 5
    assert torch.equal(torch.random.get_rng_state(), before)
    assert model.training and not model[-1].training
    assert model[-1].weight.requires_grad and model[-1].weight.grad.eq(1).all()
    probe = Probe(build_attack({"name": "pgd", "eps": 0.2, "alpha": 2 / 255, "steps": 20}), 0.2)
    for name, target in models.items():
        direct = evaluate_model(target, loader, {"pgd20": probe}, device=device, max_samples=5, seed=7)
        assert report["transfer_robust_acc"][name][name] == direct.probes["pgd20"]["robust_accuracy"]
        assert report["transfer_asr"][name]["wrong"] is None
        assert report["transfer_robust_acc"][name]["clean"] <= report["clean_acc"]["clean"]
    assert report["bounds_valid"]


def test_invalid_transfer_and_empty_loader_restore_state():
    models, loader = _fixture()
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="bounds"):
        evaluate_transfer_matrix(models, loader, lambda _: lambda model, x, y: x + 1,
                                 device=device, eps=0.1)
    assert all(model.training for model in models.values())
    empty = DataLoader(TensorDataset(torch.empty(0, 1, 2, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        evaluate_transfer_matrix(models, empty, build_attack, device=device, eps=0.1)


def test_transfer_cli_artifacts(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    namespace = runpy.run_path(str(root / "scripts/evaluate_transfer.py"))
    main = namespace["main"]
    models, loader = _fixture()
    monkeypatch.setitem(main.__globals__, "_load_test", lambda _: loader)
    monkeypatch.setitem(main.__globals__, "build_model", lambda name: models[name])
    checkpoint_root = tmp_path / "checkpoint dir"
    checkpoint_root.mkdir()
    for name, model in models.items():
        save_checkpoint(checkpoint_root / f"{name}.pt", {
            "epoch": 0, "model_state_dict": model.state_dict(), "optimizer_state_dict": {},
            "scheduler_state_dict": None, "best_robust_acc": None,
            "rng_state": capture_rng_state(), "metadata": {
                "seed": 42, "git_commit": "f" * 40, "config": {}, "gpu_name": None, "timestamp": "",
            },
        })
    config = tmp_path / "config.yaml"
    config.write_text(
        "data: {batch_size: 2}\nmodels:\n" + "".join(
            f"  {name}: {{model: {{name: {name}}}, checkpoint: {name}.pt}}\n" for name in models
        ), encoding="utf-8",
    )
    output = tmp_path / "output dir"
    monkeypatch.setattr(sys, "argv", ["evaluate_transfer", "--config", str(config),
                                     "--checkpoint-root", str(checkpoint_root),
                                     "--output-dir", str(output), "--device", "cpu", "--max-samples", "5"])
    main()
    report = json.loads((output / "transfer_report.json").read_text(encoding="utf-8"))
    assert report["num_samples"] == 5 and len(report["checkpoints"]["robust"]["sha256"]) == 64
    with (output / "transfer_matrix.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 9
    for extension in ("csv", "md"):
        assert b"\r" not in (output / f"transfer_matrix.{extension}").read_bytes()
    with Image.open(output / "transfer_heatmap.png") as chart:
        assert chart.info["dpi"][0] == pytest.approx(300, abs=0.01)
