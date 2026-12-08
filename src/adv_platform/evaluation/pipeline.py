"""Evaluation entry points for CIFAR-10 benchmark data and model provenance."""

import hashlib
import json
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Literal

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from adv_platform.attacks import BaseAttack, build_attack
from adv_platform.evaluation.evaluator import Probe, evaluate_model
from adv_platform.evaluation.plotting import plot_examples, plot_robustness_curves
from adv_platform.evaluation.reporting import write_report
from adv_platform.evaluation.sanity_checks import run_sanity_checks
from adv_platform.evaluation.schema import EvaluationProvenance, EvaluationReport
from adv_platform.models.resnet_cifar import build_model
from adv_platform.models.robustbench_adapter import ROBUSTBENCH_REVISION, load_robustbench_model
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


def _installed_revision(package: str) -> str | None:
    """Read a VCS installation's immutable revision from pip metadata."""
    try:
        descriptor = distribution(package).read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if descriptor is None:
        return None
    return json.loads(descriptor).get("vcs_info", {}).get("commit_id")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _provenance(
    config: dict[str, Any], *, weights_source: Literal["local", "robustbench"],
    training: dict[str, Any] | None = None,
    checkpoint: Path | None = None,
) -> EvaluationProvenance:
    recorded: EvaluationProvenance = {
        "schema_version": 1, "dataset": "cifar10", "split": "test", "evaluation_commit": None,
        "training_commit": training.get("git_commit") if training else None,
        "checkpoint_sha256": _sha256(checkpoint) if checkpoint is not None else None,
        "weights_source": weights_source,
        "torchvision_version": str(torchvision.__version__),
        "autoattack_revision": (
            _installed_revision("autoattack") if config.get("evaluation", {}).get("autoattack") else None
        ),
    }
    if training:
        recorded.update(
            training_config=training["config"], training_seed=training["seed"],
            training_gpu_name=training.get("gpu_name"), training_git_dirty=training.get("git_dirty"),
            training_torch_version=training.get("torch_version"),
            training_cuda_version=training.get("cuda_version"),
            ema_weights_exported=training.get("ema_weights_exported", False),
        )
    return recorded


def run_evaluation(
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    attack_factory: AttackFactory | None = None,
    checkpoint_path: str | Path | None = None,
    max_batches: int | None = None,
) -> Path:
    """Evaluate exactly the configured test examples and write report artifacts."""
    if not config["model"].get("normalized", True):
        raise ValueError("Evaluation requires a normalized model")
    seed = config["seed"]
    seed_everything(seed)
    device = resolve_device(config["device"])
    paths = config["paths"]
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
    provenance = None
    if config.get("evaluation", {}).get("record_provenance", False):
        provenance = _provenance(
            config, weights_source="local", training=state["metadata"], checkpoint=source,
        )
    return _evaluate_loaded(
        model, config, device, str(source), max_samples, attack_factory or build_attack, provenance,
        checkpoint_path=checkpoint_path, max_batches=max_batches,
    )


def run_external_evaluation(
    config: dict[str, Any], *, max_samples: int | None = None,
    attack_factory: AttackFactory | None = None,
) -> Path:
    """Evaluate a pinned RobustBench model without loading a local training checkpoint."""
    options = dict(config["model"])
    if options.pop("source", None) != "robustbench":
        raise ValueError("External evaluation requires model.source: robustbench")
    if config.get("resume") is not None:
        raise ValueError("External evaluation selects weights using model.id")
    model_id = options.pop("id")
    norm = config.get("evaluation", {}).get("norm", "Linf")
    if options.setdefault("threat_model", norm) != norm:
        raise ValueError("RobustBench threat model must match evaluation.norm")
    revision = _installed_revision("robustbench")
    if revision != ROBUSTBENCH_REVISION:
        raise ValueError("Install the pinned RobustBench revision from requirements-robustbench.txt")
    seed_everything(config["seed"])
    device = resolve_device(config["device"])
    model = load_robustbench_model(model_id, **options).to(device)
    checkpoint = None
    if model_id == "Carmon2019Unlabeled":
        # The pinned upstream loader reads a single file for this model.
        model_dir = options.get("model_dir")
        cache_root = Path("models" if model_dir is None else model_dir)
        checkpoint = cache_root / "cifar10" / norm / f"{model_id}.pt"
    provenance = _provenance(config, weights_source="robustbench", checkpoint=checkpoint)
    provenance.update(model_id=model_id, upstream_revision=revision)
    return _evaluate_loaded(
        model, config, device, f"robustbench:{model_id}", max_samples,
        attack_factory or build_attack, provenance,
    )


def _evaluate_loaded(
    model: nn.Module, config: dict[str, Any], device: torch.device, source: str,
    max_samples: int | None, attack_factory: AttackFactory, provenance: EvaluationProvenance | None,
    *, checkpoint_path: str | Path | None = None, max_batches: int | None = None,
) -> Path:
    """Share the CIFAR-10 test loader, probes, metrics and output across weight sources."""
    seed = config["seed"]
    paths = config["paths"]
    evaluation = config.get("evaluation", {})
    if max_samples is not None:
        evaluation = {**evaluation, "max_samples": max_samples}
        config = {**config, "evaluation": evaluation}
    probes, benchmark, sweep = _build_probes(evaluation, attack_factory, seed)
    metadata = experiment_metadata(config, seed, device)
    loader = _load_test(config)
    identity = None
    if checkpoint_path is not None:
        if metadata["git_commit"] is None or metadata["git_dirty"]:
            raise ValueError("Resumable evaluation requires a committed, clean source revision")
        identity = {
            "dataset": "cifar10", "split": "test", "model": config["model"],
            "evaluation": evaluation, "checkpoint_sha256": _sha256(Path(source)),
            "evaluation_commit": metadata["git_commit"],
            "torch_version": metadata["torch_version"],
            "cuda_version": metadata["cuda_version"], "gpu_name": metadata["gpu_name"],
            "torchvision_version": str(torchvision.__version__),
            "autoattack_revision": _installed_revision("autoattack"),
        }
    results = evaluate_model(
        model, loader, probes, device=device, max_samples=evaluation.get("max_samples"),
        ece_bins=evaluation.get("ece_bins", 15), example_probe="pgd20", seed=seed,
        checkpoint_path=checkpoint_path, checkpoint_identity=identity, max_batches=max_batches,
    )
    curve = [
        {"epsilon": budget, "robust_acc": results.probes[key]["robust_accuracy"]}
        for budget, key in sweep.items()
    ]
    report: EvaluationReport = {
        "clean_acc": results.clean["accuracy"],
        "robust_acc": {name: results.probes[name]["robust_accuracy"] for name in benchmark},
        "epsilon_curves": {"pgd20": curve},
        "sanity_checks": run_sanity_checks(
            results, curve, num_classes=config["model"].get("num_classes", 10),
        ),
        "num_samples": results.num_samples,
        "checkpoint": source,
        "metadata": metadata,
        "clean_metrics": results.clean,
        "probe_metrics": results.probes,
    }
    if provenance is not None:
        provenance["evaluation_commit"] = metadata["git_commit"]
        report["provenance"] = provenance
    if checkpoint_path is not None:
        report["evaluation_resume"] = {
            "schema_version": 1, "checkpoint_sha256": _sha256(Path(checkpoint_path)),
            "completed_samples": results.num_samples,
            "total_batches": (results.num_samples + loader.batch_size - 1) // loader.batch_size,
            "checkpoint_interval_batches": 1, "batch_size": loader.batch_size,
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
