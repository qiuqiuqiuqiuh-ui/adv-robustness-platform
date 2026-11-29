import csv
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.defenses import training
from adv_platform.evaluation import pipeline
from adv_platform.models.normalization import NormalizedModel
from adv_platform.utils.checkpoint import load_checkpoint
from adv_platform.utils.config import load_config

RUNS = (
    ("erm", "cifar10_erm", "best_clean.pt"),
    ("pgd_at", "cifar10_pgd_at", "best_robust.pt"),
    ("trades", "cifar10_trades", "best_robust.pt"),
)


def test_full_pipeline_and_cross_model_reports(tmp_path: Path, monkeypatch) -> None:
    # Substitute only data and the backbone. Exercise production CLIs and project components.
    images = torch.rand(16, 3, 8, 8, generator=torch.Generator().manual_seed(19))
    labels = torch.arange(len(images)) % 2

    def loader(section, *, shuffle=False):
        return DataLoader(
            TensorDataset(images[section], labels[section]), batch_size=2,
            shuffle=shuffle, generator=torch.Generator().manual_seed(section.start),
        )

    def small_model(**config):
        return NormalizedModel(
            nn.Sequential(
                nn.Conv2d(3, 4, kernel_size=3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, config["num_classes"]),
            ),
            (0.5,) * 3, (0.25,) * 3,
        )

    monkeypatch.setattr(training, "build_model", small_model)
    monkeypatch.setattr(pipeline, "build_model", small_model)
    monkeypatch.setattr(training, "build_cifar10_train_val_loaders",
                        lambda *a, **k: (loader(slice(0, 8), shuffle=True), loader(slice(8, 12))))
    monkeypatch.setattr(pipeline, "_load_test", lambda cfg: loader(slice(12, 16)))

    def run(script, *args):
        path = f"scripts/{script}.py"
        monkeypatch.setattr(sys, "argv", [path, *map(str, args)])
        runpy.run_path(path, run_name="__main__")

    reports_dir = tmp_path / "drive reports"
    for method, name, winner in RUNS:
        config = load_config("configs/smoke_cpu.yaml")
        config.update(smoke=False, model={**config["model"], "num_classes": 2})
        attack = {"name": "pgd", "norm": "Linf", "eps": 8 / 255, "alpha": 2 / 255, "steps": 2}
        config["training"].update(method=method, epochs=2, use_amp=False, attack=attack, beta=6.0)
        config["optimizer"]["momentum"] = 0.9
        config["scheduler"] = {"name": "multistep", "milestones": [1, 2], "gamma": .5}
        config["evaluation"] = {
            "validation_attack": attack,
            "epsilon_sweep": [0, 4 / 255, 8 / 255],
            "large_eps": .5,
            "autoattack": False,
        }
        config_file = tmp_path / f"{name}.yaml"
        config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
        checkpoint_dir = tmp_path / "checkpoints" / name
        log_dir = tmp_path / "logs" / name
        report_dir = reports_dir / name
        args = [
            "--config", config_file, "--checkpoint-dir", checkpoint_dir,
            "--log-dir", log_dir, "--report-dir", report_dir,
        ]

        run("train", *args, "--resume", "auto")
        initial = load_checkpoint(checkpoint_dir / "latest.pt")
        assert initial["epoch"] == 1
        assert (checkpoint_dir / winner).is_file()

        config["training"]["epochs"] = 3
        config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
        run("train", *args, "--resume", "auto")
        resumed = load_checkpoint(checkpoint_dir / "latest.pt")
        previous = load_checkpoint(checkpoint_dir / "latest_prev.pt")
        assert resumed["epoch"] == resumed["scheduler_state_dict"]["last_epoch"] - 1 == 2
        assert previous["epoch"] == 1
        torch.testing.assert_close(previous["model_state_dict"], initial["model_state_dict"])
        assert {"train", "val"} == set(resumed["loader_rng_state"])
        records = [
            json.loads(line)
            for line in (log_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert [entry["epoch"] for entry in records] == [0, 1, 2]
        assert (records[-1]["val_robust_acc"] is None) == (method == "erm")

        run("evaluate", *args, "--max-samples", 4)
        report = json.loads((report_dir / "eval_report.json").read_text(encoding="utf-8"))
        assert Path(report["checkpoint"]) == checkpoint_dir / winner
        assert report["num_samples"] == 4
        assert set(report["robust_acc"]) == {"fgsm", "pgd20"}
        assert report["sanity_checks"]["perturbation_bounds"]["status"] == "PASS"
        assert set(report["sanity_checks"]) == {
            "epsilon_monotonicity", "iterative_vs_single_step", "large_budget", "perturbation_bounds",
        }
        assert [point["epsilon"] for point in report["epsilon_curves"]["pgd20"]] == [
            0, 4 / 255, 8 / 255,
        ]
        for result in (
            "summary.csv", "summary.md", "robustness_curves.png", "adversarial_examples.png",
        ):
            assert (report_dir / result).stat().st_size > 0

    overview = tmp_path / "benchmark summary"
    run("aggregate_results", "--reports-dir", reports_dir, "--output-dir", overview,
        "--expected-samples", 4)
    with (overview / "comparison_table.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["method"] for row in rows] == [item[0] for item in RUNS]
    assert all(row["num_samples"] == "4" and row["fgsm"] and row["pgd20"] for row in rows)
    assert all(row["autoattack"] == "" for row in rows)
    assert "| TRADES |" in (overview / "comparison_table.md").read_text(encoding="utf-8")
    for filename in ("comparison_table.md", "comparison_table.csv"):
        assert b"\r\n" not in (overview / filename).read_bytes()
    with Image.open(overview / "robustness_curves.png") as chart:
        assert chart.format == "PNG" and chart.info["dpi"][0] == pytest.approx(300, abs=.01)

    mismatched = reports_dir / "cifar10_trades/eval_report.json"
    report = json.loads(mismatched.read_text(encoding="utf-8"))
    report["num_samples"] = 3
    mismatched.write_text(json.dumps(report), encoding="utf-8")
    rejected = tmp_path / "rejected summary"
    with pytest.raises(SystemExit) as invalid:
        run("aggregate_results", "--reports-dir", reports_dir, "--output-dir", rejected)
    assert invalid.value.code == 2 and not rejected.exists()


@pytest.mark.parametrize(("method", "name", "winner"), RUNS)
def test_benchmark_configs_share_the_registered_protocol(method, name, winner) -> None:
    cfg = load_config(f"configs/{name}.yaml")
    assert cfg["training"]["method"] == method
    assert cfg["training"]["epochs"] == 100 and cfg["data"]["val_size"] == 5000
    assert cfg["data"]["batch_size"] == 128
    assert cfg["scheduler"]["name"] == "cosine"
    assert cfg["optimizer"] == {
        "name": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4,
    }
    assert cfg["evaluation"] == {
        "eps": 8 / 255, "alpha": 2 / 255, "autoattack": True, "autoattack_batch_size": 128,
    }
    if method != "erm":
        attack = cfg["training"]["attack"]
        assert (attack["norm"], attack["eps"], attack["alpha"], attack["steps"]) == (
            "Linf", 8 / 255, 2 / 255, 10,
        )
    if method == "trades":
        assert cfg["training"]["beta"] == 6.0
