import copy
import json
import runpy
import sys

import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks import PGD, BaseAttack
from adv_platform.evaluation import pipeline
from adv_platform.evaluation.evaluator import Probe, evaluate_model
from adv_platform.evaluation.resume import (
    EvaluationPaused,
    load_evaluation_state,
    save_evaluation_state,
)
from adv_platform.utils.checkpoint import experiment_metadata, save_checkpoint
from adv_platform.utils.seed import capture_rng_state


class Classifier(nn.Module):
    def forward(self, images):
        signal = images.flatten(1).mean(1) - .5
        return torch.stack((-signal, signal), dim=1) * 8


def loader(shuffle=False):
    images = torch.linspace(.15, .85, 7).reshape(7, 1, 1, 1).expand(7, 3, 2, 2)
    return DataLoader(TensorDataset(images, torch.tensor([0, 1, 0, 1, 1, 0, 1])),
                      batch_size=2, shuffle=shuffle)


def probes():
    return {"pgd20": Probe(PGD(eps=.5, alpha=.1, steps=2, norm="L2"), .5, "L2")}


def compare_metrics(left, right):
    assert left.num_samples == right.num_samples
    assert left.clean == right.clean  # Includes exact full-population ECE, loss and confidence.
    for name in left.probes:
        for key in ("accuracy", "loss", "confidence", "ece", "robust_accuracy", "bounds_valid"):
            assert left.probes[name][key] == right.probes[name][key]
    for key in vars(left.examples):
        torch.testing.assert_close(getattr(left.examples, key), getattr(right.examples, key),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("max_samples", [None, 5])
def test_multiple_segments_equal_continuous_and_finished_resume_is_free(tmp_path, max_samples):
    options = dict(device=torch.device("cpu"), seed=42, example_probe="pgd20",
                   max_samples=max_samples)
    continuous = evaluate_model(Classifier(), loader(), probes(), **options)
    path = tmp_path / "state.pt"
    model = Classifier().train()
    count = max_samples or 7
    for completed in range(2, count, 2):
        with pytest.raises(EvaluationPaused) as pause:
            evaluate_model(model, loader(), probes(), **options, checkpoint_path=path,
                           checkpoint_identity={"weights": "sha", "runtime": "T4"}, max_batches=1)
        assert pause.value.completed == completed and model.training
        saved = load_evaluation_state(path)
        assert saved["clean"]["count"] == completed
    resumed = evaluate_model(model, loader(), probes(), **options, checkpoint_path=path,
                             checkpoint_identity={"weights": "sha", "runtime": "T4"}, max_batches=1)
    compare_metrics(continuous, resumed)
    snapshot = path.read_bytes()
    finished = evaluate_model(model, loader(), probes(), **options, checkpoint_path=path,
                              checkpoint_identity={"weights": "sha", "runtime": "T4"}, max_batches=1)
    compare_metrics(resumed, finished)
    assert path.read_bytes() == snapshot  # No attack or snapshot rewrite after full coverage.


def test_interrupted_batch_does_not_commit_partial_probe_statistics(tmp_path):
    class Fails(BaseAttack):
        def __init__(self):
            self.calls = 0

        def generate(self, model, images, labels):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated disconnect")
            return images.clone()

    path = tmp_path / "state.pt"
    options = dict(device=torch.device("cpu"), seed=42, checkpoint_path=path,
                   checkpoint_identity={"weights": "sha"}, example_probe="pgd20")
    interrupted = {**probes(), "other": Probe(Fails(), 0)}
    with pytest.raises(RuntimeError, match="disconnect"):
        evaluate_model(Classifier(), loader(), interrupted, **options)
    assert load_evaluation_state(path)["next_batch"] == 1
    good = {**probes(), "other": Probe(PGD(eps=0, alpha=.1, steps=1), 0)}
    resumed = evaluate_model(Classifier(), loader(), good, **options)
    continuous = evaluate_model(Classifier(), loader(), good, device=torch.device("cpu"),
                                seed=42, example_probe="pgd20")
    compare_metrics(resumed, continuous)


def test_identity_coverage_and_corruption_are_rejected(tmp_path):
    path = tmp_path / "state.pt"
    options = dict(device=torch.device("cpu"), seed=42, checkpoint_path=path,
                   checkpoint_identity={"weights": "sha", "runtime": "T4"}, max_batches=1)
    with pytest.raises(EvaluationPaused):
        evaluate_model(Classifier(), loader(), probes(), **options)
    for replacement in ({"weights": "other", "runtime": "T4"},
                        {"weights": "sha", "runtime": "A100"}):
        with pytest.raises(ValueError, match="identity mismatch"):
            evaluate_model(Classifier(), loader(), probes(),
                           **{**options, "checkpoint_identity": replacement})
    with pytest.raises(ValueError, match="identity mismatch"):
        evaluate_model(Classifier(), loader(), probes(), **options, ece_bins=10)
    with pytest.raises(ValueError, match="sequential"):
        evaluate_model(Classifier(), loader(shuffle=True), probes(), **options)
    saved = load_evaluation_state(path)
    altered = copy.deepcopy(saved)
    altered["next_batch"] = 2
    save_evaluation_state(path, altered)
    with pytest.raises(ValueError, match="coverage"):
        evaluate_model(Classifier(), loader(), probes(), **options)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        evaluate_model(Classifier(), loader(), probes(), **options)


def test_atomic_replacement_failure_preserves_last_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    save_evaluation_state(path, {"schema_version": 1, "value": 1})
    original = path.read_bytes()

    def fail(*args):
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr("adv_platform.evaluation.resume.os.replace", fail)
    with pytest.raises(OSError, match="filesystem"):
        save_evaluation_state(path, {"schema_version": 1, "value": 2})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_cli_pauses_without_partial_report_then_publishes_full_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "build_model", lambda **options: Classifier())
    monkeypatch.setattr(pipeline, "_load_test", lambda config: loader())
    original_metadata = pipeline.experiment_metadata

    def clean_metadata(*args):
        return {**original_metadata(*args), "git_commit": "fixed-code-sha", "git_dirty": False}

    monkeypatch.setattr(pipeline, "experiment_metadata", clean_metadata)
    save_checkpoint(tmp_path / "weights.pt", {
        "epoch": 92, "model_state_dict": {}, "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": .7,
        "rng_state": capture_rng_state(),
        "metadata": experiment_metadata({}, 42, torch.device("cpu")),
    })
    config = {"seed": 42, "device": "cpu", "model": {"num_classes": 2},
              "data": {"batch_size": 2},
              "evaluation": {"norm": "L2", "eps": .5, "alpha": .1,
                             "epsilon_sweep": [0, .5], "large_eps": None}}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    command = ["scripts/evaluate.py", "--config", str(config_path),
               "--resume", str(tmp_path / "weights.pt"),
               "--checkpoint-dir", str(tmp_path), "--report-dir", str(tmp_path / "reports"),
               "--log-dir", str(tmp_path / "logs"),
               "--evaluation-state", str(tmp_path / "state.pt"), "--max-batches", "2"]
    monkeypatch.setattr(sys, "argv", command)
    runpy.run_path("scripts/evaluate.py", run_name="__main__")
    assert "EVAL_PAUSED samples=4/7" in capsys.readouterr().out
    assert not (tmp_path / "reports").exists()
    runpy.run_path("scripts/evaluate.py", run_name="__main__")
    report = json.loads((tmp_path / "reports/eval_report.json").read_text(encoding="utf-8"))
    assert report["num_samples"] == report["evaluation_resume"]["completed_samples"] == 7
    assert report["evaluation_resume"]["total_batches"] == 4
    assert report["evaluation_resume"]["checkpoint_interval_batches"] == 1
