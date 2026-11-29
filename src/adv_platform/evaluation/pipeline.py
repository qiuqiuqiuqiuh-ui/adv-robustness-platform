"""Evaluation entry point for independent CIFAR-10 benchmark data."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from adv_platform.attacks import BaseAttack, build_attack
from adv_platform.evaluation.evaluator import Probe, evaluate_model
from adv_platform.evaluation.plotting import plot_examples, plot_robustness_curves
from adv_platform.evaluation.reporting import write_report
from adv_platform.evaluation.sanity_checks import run_sanity_checks
from adv_platform.evaluation.schema import EvaluationReport
from adv_platform.models.resnet_cifar import build_model
from adv_platform.utils.checkpoint import experiment_metadata
from adv_platform.utils.config import resolve_device
from adv_platform.utils.logging import JsonlLogger
from adv_platform.utils.resume import CheckpointManager
from adv_platform.utils.seed import seed_everything

AttackFactory = Callable[[dict[str, Any]], BaseAttack]
_DEFAULT_SWEEP = (0, 2 / 255, 4 / 255, 8 / 255, 12 / 255, 16 / 255)
_L2_SWEEP = (0, 0.25, 0.5, 0.75, 1.0, 1.5)


def _build_probes(
    evaluation: dict[str, Any], attack_factory: AttackFactory, seed: int
) -> tuple[dict[str, Probe], list[str], dict[float, str]]:
    norm = evaluation.get("norm", "Linf")
    if norm not in ("Linf", "L2"):
        raise ValueError("evaluation.norm must be Linf or L2")
    l2 = norm == "L2"
    eps = float(evaluation.get("eps", 0.5 if l2 else 8 / 255))
    alpha = float(evaluation.get("alpha", 0.1 if l2 else 2 / 255))

    def fgsm(budget: float) -> Probe:
        return Probe(attack_factory({"name": "fgsm", "eps": budget}), budget)

    def pgd(budget: float, step_size: float = alpha) -> Probe:
        return Probe(attack_factory({
            "name": "pgd", "eps": budget, "alpha": step_size, "steps": 20,
            "norm": norm, "random_start": True,
            "restarts": evaluation.get("restarts", 1),
        }), budget, norm)

    if l2:
        single = Probe(attack_factory({
            "name": "pgd", "eps": eps, "alpha": eps or alpha, "steps": 1,
            "norm": "L2", "random_start": False,
        }), eps, norm)
        probes = {"fgm_l2": single, "pgd20": pgd(eps)}
    else:
        probes = {"fgsm": fgsm(eps), "pgd20": pgd(eps)}
    benchmark = list(probes)
    if evaluation.get("autoattack", False):
        probes["autoattack"] = Probe(attack_factory({
            "name": "autoattack", "eps": eps, "norm": norm, "seed": seed,
            "batch_size": evaluation.get("autoattack_batch_size", 128),
        }), eps, norm)
        benchmark.append("autoattack")
    sweep = {}
    default_sweep = _L2_SWEEP if l2 else _DEFAULT_SWEEP
    for budget in sorted(set(map(float, evaluation.get("epsilon_sweep", default_sweep)))):
        # Reuse the baseline for its exact value or its five-decimal YAML spelling.
        if budget == eps or (budget > 0 and budget == round(eps, 5)):
            sweep[eps] = "pgd20"
        else:
            key = f"sweep_{budget:.17g}"
            probes[key] = pgd(budget)
            sweep[budget] = key
    large_budget = evaluation.get("large_eps", 5.0 if l2 else 0.5)
    if large_budget is not None:
        budget = float(large_budget)
        probes["large_budget"] = pgd(budget, max(alpha, budget / 8))
    return probes, benchmark, dict(sorted(sweep.items()))


def _load_test(config: dict[str, Any]) -> DataLoader:
    data = config["data"]
    test = datasets.CIFAR10(
        config["paths"]["data_dir"], train=False, transform=transforms.ToTensor(),
        download=data.get("download", False),
    )
    return DataLoader(
        test, batch_size=data["batch_size"], num_workers=data.get("num_workers", 0),
        generator=torch.Generator().manual_seed(config["seed"] + 2),
    )


def run_evaluation(
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    attack_factory: AttackFactory | None = None,
) -> Path:
    """Evaluate exactly the configured test examples and write report artifacts."""
    if not config["model"].get("normalized", True):
        raise ValueError("Evaluation requires a normalized model")
    if attack_factory is None:
        attack_factory = build_attack
    seed = config["seed"]
    seed_everything(seed)
    device = resolve_device(config["device"])
    paths = config["paths"]
    evaluation = config.get("evaluation", {})
    if max_samples is not None:
        evaluation = {**evaluation, "max_samples": max_samples}
        config = {**config, "evaluation": evaluation}
    manager = CheckpointManager(paths["checkpoint_dir"])
    resume = config["resume"]
    if resume is None:
        method = config.get("training", {}).get("method")
        resume = manager.best_clean if method == "erm" else manager.best
    loaded = manager.load(resume)
    if loaded is None:
        raise FileNotFoundError(f"No latest checkpoint in {manager.directory}")
    source, state = loaded
    model = build_model(**config["model"]).to(device)
    model.load_state_dict(state["model_state_dict"])
    probes, benchmark, sweep = _build_probes(evaluation, attack_factory, seed)
    results = evaluate_model(
        model, _load_test(config), probes, device=device, max_samples=evaluation.get("max_samples"),
        ece_bins=evaluation.get("ece_bins", 15), example_probe="pgd20", seed=seed,
    )
    curve = [
        {"epsilon": budget, "robust_acc": results.probes[key]["robust_accuracy"]}
        for budget, key in sweep.items()
    ]
    metadata = experiment_metadata(config, seed, device)
    report: EvaluationReport = {
        "clean_acc": results.clean["accuracy"],
        "robust_acc": {name: results.probes[name]["robust_accuracy"] for name in benchmark},
        "epsilon_curves": {"pgd20": curve},
        "sanity_checks": run_sanity_checks(
            results, curve, num_classes=config["model"]["num_classes"]
        ),
        "num_samples": results.num_samples,
        "checkpoint": str(source),
        "metadata": metadata,
        "clean_metrics": results.clean,
        "probe_metrics": results.probes,
    }
    report_dir = Path(paths["report_dir"])
    report_path = write_report(report_dir, report, results)
    if curve:
        plot_robustness_curves(
            report_dir / "robustness_curves.png", report["epsilon_curves"],
            norm=evaluation.get("norm", "Linf"),
        )
    if results.examples is not None:
        plot_examples(report_dir / "adversarial_examples.png", results.examples)
    JsonlLogger(Path(paths["log_dir"]) / "evaluate.jsonl").log(
        "evaluation", report=str(report_path), num_samples=results.num_samples,
        clean_acc=report["clean_acc"], robust_acc=report["robust_acc"],
    )
    return report_path
