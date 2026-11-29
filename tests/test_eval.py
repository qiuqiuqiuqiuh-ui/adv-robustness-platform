import csv
import json
import random
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks import FGSM, PGD, AutoAttackWrapper, BaseAttack, build_attack
from adv_platform.evaluation import pipeline
from adv_platform.evaluation.evaluator import Probe, evaluate_model
from adv_platform.evaluation.sanity_checks import run_sanity_checks
from adv_platform.models.normalization import NormalizedModel
from adv_platform.utils.checkpoint import experiment_metadata, save_checkpoint
from adv_platform.utils.resume import CheckpointManager
from adv_platform.utils.seed import capture_rng_state, seed_everything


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
    assert len(results.examples.labels) == 3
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
    for filename in ("eval_report.json", "summary.csv", "summary.md"):
        assert b"\r\n" not in (tmp_path / filename).read_bytes()
    for filename in ("robustness_curves.png", "adversarial_examples.png"):
        with Image.open(tmp_path / filename) as figure:
            assert figure.width > 300 and figure.info["dpi"][0] == pytest.approx(300, abs=.01)


def test_rounded_sweep_point_reuses_actual_benchmark_budget() -> None:
    eps = 8 / 255
    probes, benchmark, sweep = pipeline._build_probes(
        {"eps": eps, "epsilon_sweep": [0, .03137, eps, .031371], "large_eps": None},
        build_attack, 43,
    )
    assert benchmark == ["fgsm", "pgd20"]
    assert list(sweep) == [0, .031371, eps]
    assert sweep[eps] == "pgd20" and probes["pgd20"].eps == eps
    assert probes[sweep[0]].eps == 0
    assert probes[sweep[.031371]].eps == .031371


def test_evaluation_requires_normalized_model() -> None:
    with pytest.raises(ValueError, match="normalized model"):
        pipeline.run_evaluation({"model": {"normalized": False}})


def test_real_pgd_isolated_from_autoattack_rng(monkeypatch) -> None:
    class AutoAttackStub:
        def __init__(self, model, **options):
            pass

        def run_standard_evaluation(self, pixels, labels, *, bs):
            torch.manual_seed(999)
            random.seed(999)
            np.random.seed(999)
            return pixels

    backend = ModuleType("autoattack")
    backend.AutoAttack = AutoAttackStub
    monkeypatch.setitem(sys.modules, "autoattack", backend)

    class TracingPGD(PGD):
        def __init__(self):
            super().__init__(.1, .025, 2, random_start=True)
            self.outputs = []

        def generate(self, model, images, labels):
            result = super().generate(model, images, labels)
            self.outputs.append(result.clone())
            return result

    def run(include_autoattack):
        seed_everything(42)
        baseline = capture_rng_state()
        trace = TracingPGD()
        probes = {"pgd20": Probe(trace, .1)}
        if include_autoattack:
            probes["autoattack"] = Probe(AutoAttackWrapper(.1, seed=999), .1)
        loader = _data()
        loader.generator = torch.Generator().manual_seed(123)
        results = evaluate_model(
            FixedClassifier(), loader, probes, device=torch.device("cpu"), seed=42
        )
        after = capture_rng_state()
        assert torch.equal(baseline["torch"], after["torch"])
        assert baseline["python"] == after["python"]
        assert baseline["numpy"] == after["numpy"]
        return trace.outputs, results.probes["pgd20"]

    baseline, left = run(False)
    combined, right = run(True)
    assert len(baseline) == len(combined) == 3
    assert all(torch.equal(a, b) for a, b in zip(baseline, combined))
    for metric in ("accuracy", "robust_accuracy", "loss", "confidence", "ece", "bounds_valid"):
        assert left[metric] == right[metric]


@pytest.mark.parametrize(("method", "resume", "expected"), [
    ("erm", None, "best_clean.pt"),
    ("pgd_at", None, "best_robust.pt"),
    ("trades", "auto", "latest_prev.pt"),
    ("erm", "explicit", "best_robust.pt"),
])
def test_evaluate_cli_real_probes_and_checkpoint_selection(
    tmp_path: Path, monkeypatch, method: str, resume: str | None, expected: str
) -> None:
    def classifier(**options):
        return NormalizedModel(FixedClassifier(), (0.,) * 3, (1.,) * 3)

    monkeypatch.setattr(pipeline, "build_model", classifier)
    monkeypatch.setattr(pipeline, "_load_test", lambda config: _data())
    observations = {"fgsm": 0, "pgd": 0}

    def observe(original, name):
        def generate(self, model, images, labels):
            output = original(self, model, images, labels)
            observations[name] += not torch.equal(output, images)
            return output
        return generate

    monkeypatch.setattr(FGSM, "generate", observe(FGSM.generate, "fgsm"))
    monkeypatch.setattr(PGD, "generate", observe(PGD.generate, "pgd"))
    checkpoints = CheckpointManager(tmp_path / "checkpoints")
    first = {
        "epoch": 0, "model_state_dict": classifier().state_dict(), "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": None, "rng_state": capture_rng_state(),
        "metadata": experiment_metadata({}, 1, torch.device("cpu")),
    }
    checkpoints.save_epoch(first, val_clean_acc=.4, val_robust_acc=.8)
    checkpoints.save_epoch({**first, "epoch": 1}, val_clean_acc=.9, val_robust_acc=.7)
    if resume == "auto":
        checkpoints.latest.write_bytes(b"truncated checkpoint")

    config = {
        "seed": 11, "device": "cpu", "model": {"num_classes": 2}, "training": {"method": method},
        "evaluation": {"eps": 8 / 255, "epsilon_sweep": [0, .03137], "large_eps": None},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    command = [
        "scripts/evaluate.py", "--config", str(config_path), "--max-samples", "4",
        "--checkpoint-dir", str(checkpoints.directory), "--report-dir", str(tmp_path),
        "--log-dir", str(tmp_path),
    ]
    if resume is not None:
        command.extend(["--resume", str(checkpoints.best) if resume == "explicit" else resume])
    monkeypatch.setattr(sys, "argv", command)
    warning = pytest.warns(UserWarning, match="Ignoring unreadable") if resume == "auto" else (
        nullcontext()
    )
    with warning:
        runpy.run_path("scripts/evaluate.py", run_name="__main__")

    report = json.loads((tmp_path / "eval_report.json").read_text(encoding="utf-8"))
    assert Path(report["checkpoint"]) == checkpoints.directory / expected
    assert report["num_samples"] == 4
    assert set(report["robust_acc"]) == {"fgsm", "pgd20"}
    assert report["sanity_checks"]["perturbation_bounds"]["status"] == "PASS"
    assert [point["epsilon"] for point in report["epsilon_curves"]["pgd20"]] == [0, 8 / 255]
    assert all(count > 0 for count in observations.values())
