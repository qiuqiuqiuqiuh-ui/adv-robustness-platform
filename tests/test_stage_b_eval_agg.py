import json

import pytest
import torch
from matplotlib.figure import Figure
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks import build_attack
from adv_platform.evaluation import pipeline
from adv_platform.evaluation.plotting import plot_robustness_curves
from adv_platform.utils.checkpoint import save_checkpoint
from adv_platform.utils.seed import capture_rng_state


def test_formal_l2_pipeline(tmp_path, monkeypatch):
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    pixels = torch.linspace(0, 1, 16).reshape(4, 1, 2, 2)
    labels = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(pixels, labels), batch_size=3)
    monkeypatch.setattr(pipeline, "build_model", lambda **_: model)
    monkeypatch.setattr(pipeline, "_load_test", lambda _: loader)
    checkpoint = tmp_path / "best_robust.pt"
    save_checkpoint(checkpoint, {
        "epoch": 0, "model_state_dict": model.state_dict(), "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": 0.5, "rng_state": capture_rng_state(),
        "metadata": {"seed": 42, "git_commit": None, "config": {}, "gpu_name": None, "timestamp": ""},
    })
    seen = []

    def attack_factory(spec):
        seen.append(spec.copy())
        if spec["name"] == "autoattack":
            # Optional upstream dependency is intentionally absent in the CPU CI environment.
            return build_attack({"name": "pgd", "norm": spec["norm"], "eps": spec["eps"],
                                 "alpha": 0.1, "steps": 2})
        return build_attack(spec)

    config = {
        "seed": 42, "device": "cpu", "resume": None, "model": {"num_classes": 2},
        "training": {"method": "trades"},
        "paths": {"checkpoint_dir": str(tmp_path), "report_dir": str(tmp_path),
                  "log_dir": str(tmp_path)},
        "evaluation": {"norm": "L2", "autoattack": True},
    }
    report = json.loads(pipeline.run_evaluation(config, attack_factory=attack_factory).read_text())
    assert report["num_samples"] == 4
    assert set(report["robust_acc"]) == {"fgm_l2", "pgd20", "autoattack"}
    assert report["sanity_checks"]["perturbation_bounds"]["status"] == "PASS"
    assert "FGM-L2" in report["sanity_checks"]["iterative_vs_single_step"]["detail"]
    assert [point["epsilon"] for point in report["epsilon_curves"]["pgd20"]] == [
        0.0, 0.25, 0.5, 0.75, 1.0, 1.5,
    ]
    assert all(spec["norm"] == "L2" for spec in seen)
    assert seen[0]["steps"] == 1 and not seen[0]["random_start"] and seen[0]["alpha"] == 0.5
    assert next(spec for spec in seen if spec["name"] == "autoattack")["eps"] == 0.5
    with Image.open(tmp_path / "robustness_curves.png") as chart:
        assert chart.info["dpi"][0] == pytest.approx(300, abs=0.01)


def test_l2_zero_budget_and_plot_units(monkeypatch, tmp_path):
    probes, _, _ = pipeline._build_probes(
        {"norm": "L2", "eps": 0, "epsilon_sweep": [0], "large_eps": None}, build_attack, 42,
    )
    assert probes["fgm_l2"].norm == "L2" and probes["fgm_l2"].eps == 0
    with pytest.raises(ValueError, match="Linf or L2"):
        pipeline._build_probes({"norm": "L1"}, build_attack, 42)

    def check_plot(fig, *args, **kwargs):
        assert list(fig.axes[0].lines[0].get_xdata()) == [0, 0.5]
        assert fig.axes[0].get_xlabel() == "Pixel-space L2 epsilon"

    monkeypatch.setattr(Figure, "savefig", check_plot)
    plot_robustness_curves(tmp_path / "l2.png", {"PGD-20": [
        {"epsilon": 0, "robust_acc": 1}, {"epsilon": 0.5, "robust_acc": 0.4},
    ]}, norm="L2")
