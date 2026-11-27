import csv
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks.base import BaseAttack
from adv_platform.evaluation import pipeline
from adv_platform.evaluation.evaluator import Probe, evaluate_model
from adv_platform.evaluation.sanity_checks import run_sanity_checks
from adv_platform.utils.checkpoint import experiment_metadata, save_checkpoint
from adv_platform.utils.seed import capture_rng_state


class FixedClassifier(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        signal = x.flatten(1).mean(dim=1) - 0.5
        return torch.stack((-signal, signal), dim=1) * 8


class FakeProbe(BaseAttack):
    def __init__(self, delta: float) -> None:
        self.delta = delta
        self.observed = []

    def generate(self, model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
        assert not model.training
        self.observed.append(len(x))
        return (x + self.delta).clamp(0, 1).detach()


def _data() -> DataLoader:
    values = torch.tensor([0.2, 0.45, 0.7, 0.7, 0.3])
    images = values[:, None, None, None] * torch.ones(5, 3, 8, 8)
    labels = torch.tensor([0, 0, 1, 0, 0])
    return DataLoader(TensorDataset(images, labels), batch_size=2)


def test_evaluator_caps_batches_and_records_robust_not_recovered_errors() -> None:
    model = FixedClassifier().train()
    attack = FakeProbe(0.1)
    results = evaluate_model(
        model, _data(), {"fgsm": Probe(attack, 0.1)}, device=torch.device("cpu"),
        max_samples=3, example_probe="fgsm",
    )
    assert model.training and attack.observed == [2, 1]
    assert results.num_samples == 3 and results.clean["accuracy"] == 1
    assert results.probes["fgsm"]["robust_accuracy"] == pytest.approx(2 / 3)
    assert results.probes["fgsm"]["bounds_valid"]
    assert results.probes["fgsm"]["seconds_per_sample"] >= 0
    assert results.probes["fgsm"]["peak_cuda_bytes"] is None
    assert results.examples is not None and results.examples.clean.grad_fn is None
    assert all(isinstance(value, float) for value in results.clean.values())
    assert 0 <= results.clean["ece"] <= 1
    recovered = evaluate_model(
        model, _data(), {"pgd20": Probe(FakeProbe(-.3), .3)}, device=torch.device("cpu"),
    ).probes["pgd20"]
    assert recovered["robust_accuracy"] < recovered["accuracy"]


def test_sanity_check_flags_observed_anomalies() -> None:
    results = evaluate_model(
        FixedClassifier(), _data(),
        {"fgsm": Probe(FakeProbe(.3), .1), "pgd20": Probe(FakeProbe(0), .1)},
        device=torch.device("cpu"),
    )
    curve = [{"epsilon": 0.01, "robust_acc": 0.4}, {"epsilon": 0.03, "robust_acc": 0.5}]
    statuses = run_sanity_checks(results, curve, num_classes=2)
    assert statuses["epsilon_monotonicity"]["status"] == "WARN"
    assert statuses["iterative_vs_single_step"]["status"] == "WARN"
    assert statuses["perturbation_bounds"]["status"] == "FAIL"
    normal = evaluate_model(
        FixedClassifier(), _data(),
        {"fgsm": Probe(FakeProbe(0), .1), "pgd20": Probe(FakeProbe(.3), .3),
         "large_budget": Probe(FakeProbe(.5), .5)},
        device=torch.device("cpu"),
    )
    statuses = run_sanity_checks(normal, list(reversed([
        {"epsilon": .03, "robust_acc": .4}, {"epsilon": .01, "robust_acc": .5},
    ])), num_classes=2)
    assert all(result["status"] == "PASS" for result in statuses.values())


def test_pipeline_writes_report_tables_and_pngs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "build_model", lambda **options: FixedClassifier())
    monkeypatch.setattr(pipeline, "_load_test", lambda config: _data())
    mock_configs = []

    def mock_factory(settings):
        mock_configs.append(settings)
        return FakeProbe(settings["eps"])

    device = torch.device("cpu")
    save_checkpoint(tmp_path / "best_robust.pt", {
        "epoch": 0, "model_state_dict": {}, "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": .5,
        "rng_state": capture_rng_state(), "metadata": experiment_metadata({}, 1, device),
    })
    config = {
        "seed": 1, "device": "cpu", "resume": None,
        "paths": {key: str(tmp_path) for key in ("checkpoint_dir", "log_dir", "report_dir")},
        "model": {"num_classes": 2},
        "evaluation": {"eps": .1, "epsilon_sweep": [0, .1], "autoattack": True},
    }
    path = pipeline.run_evaluation(config, max_samples=3, attack_factory=mock_factory)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert set(report["robust_acc"]) == {"fgsm", "pgd20", "autoattack"}
    assert report["metadata"]["config"]["evaluation"]["max_samples"] == 3
    assert report["num_samples"] == 3 and report["checkpoint"].endswith("best_robust.pt")
    assert len(report["epsilon_curves"]["pgd20"]) == 2
    assert report["sanity_checks"]["perturbation_bounds"]["status"] == "PASS"
    assert report["clean_metrics"]["ece"] >= 0
    assert next(item for item in mock_configs if item["name"] == "autoattack")["seed"] == 1
    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["method"] for row in rows] == ["clean", "fgsm", "pgd20", "autoattack"]
    assert "| pgd20 |" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    for filename in ("robustness_curves.png", "adversarial_examples.png"):
        with Image.open(tmp_path / filename) as figure:
            assert figure.width > 300 and figure.info["dpi"][0] == pytest.approx(300, abs=.01)
