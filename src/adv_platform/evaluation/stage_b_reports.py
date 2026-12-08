"""Validate Stage B experiment cohorts before writing statistical summaries."""

import argparse
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from yaml import YAMLError

from adv_platform.utils.config import load_config

METHODS = ("erm", "pgd_at", "trades")
METHOD_LABELS = {"erm": "Standard ERM", "pgd_at": "PGD-AT", "trades": "TRADES"}
RunKey = tuple[str, int, float | bool | None]


@dataclass(frozen=True)
class Observation:
    """One complete run from a manifest, with evaluated metrics in [0, 1]."""

    method: str
    seed: int
    beta: float | None
    metrics: dict[str, float]
    curve: list[float]
    warnings: tuple[str, ...]
    ema: bool | None = None


@dataclass(frozen=True)
class Cohort:
    """Ordered observations with one verified evaluation protocol."""

    protocol: dict[str, Any]
    observations: list[Observation]

    @property
    def description(self) -> str:
        return (
            f"CIFAR-10 test · {self.protocol['num_samples']} images per run · "
            f"{self.protocol['norm']} ε={self.protocol['eps']:.8g} · "
            f"evaluation {self.protocol['evaluation_commit'][:12]} · "
            f"training {self.protocol['training_commit'][:12]}"
        )


def _sha(value: object, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _number(value: object, name: str, lower: float, upper: float = math.inf) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} is outside its numeric range")
    return float(value)


def _identity_values(manifest: dict, kind: str) -> list[RunKey]:
    if manifest["schema_version"] != 1 or manifest["kind"] != kind:
        raise ValueError(f"Expected a version 1 {kind} manifest")
    if kind == "multiseed":
        seeds = manifest["required_seeds"]
        methods = manifest["required_methods"]
        if (
            not isinstance(seeds, list) or len(seeds) < 2
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(seeds) != len(set(seeds))
        ):
            raise ValueError("required_seeds needs at least two distinct integer seeds")
        if not isinstance(methods, list) or len(methods) != len(METHODS) or set(methods) != set(METHODS):
            raise ValueError("required_methods must contain erm, pgd_at and trades")
        return [(method, seed, None) for method, seed in product(METHODS, seeds)]
    seed = manifest["required_seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("required_seed must be an integer in [0, 2**32)")
    if kind == "l2":
        return [(method, seed, None) for method in METHODS]
    if kind == "ema":
        return [(method, seed, enabled) for method, enabled in product(METHODS[1:], (False, True))]
    betas = [_number(value, "required beta", 0) for value in manifest["required_betas"]]
    if len(betas) < 2 or len(betas) != len(set(betas)):
        raise ValueError("Pareto manifest needs one integer seed and distinct betas")
    return [("trades", seed, beta) for beta in sorted(betas)]


def _check_weight_config(metadata: dict, provenance: dict, method: str, seed: int, beta: float | None):
    config = metadata["config"]
    training_config = provenance["training_config"]
    training = dict(training_config["training"])
    training.pop("stop_after_epoch", None)
    evaluated_training = dict(config["training"])
    evaluated_training.pop("stop_after_epoch", None)
    if training != evaluated_training or training["method"] != method:
        raise ValueError("evaluation and checkpoint training configurations disagree with the manifest")
    if metadata["seed"] != seed or provenance["training_seed"] != seed or training_config["seed"] != seed:
        raise ValueError("evaluation and checkpoint seeds disagree with the manifest")
    if beta is not None:
        if _number(training.pop("beta"), "checkpoint beta", 0) != beta:
            raise ValueError("checkpoint beta disagrees with the manifest")
    return training_config, training


def _archive_receipt(report: Path) -> Path | None:
    """Find a Colab completion receipt in the original evaluation archive layout."""
    evaluation = report.parent.parent
    if report.parent.name == "reports" and evaluation.name.startswith("evaluation-"):
        receipt = evaluation.parent / "evaluation-complete.json"
        if receipt.is_file():
            return receipt
    return None


def _check_runtime_lineage(
    path: Path, report_sha256: str, observed: Observation, protocol: dict, checkpoint_sha256: str,
) -> None:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    identity = receipt["identity"]
    if (
        receipt["files"]["reports/eval_report.json"] != report_sha256
        or receipt["best_sha256"] != checkpoint_sha256
        or receipt["num_samples"] != protocol["num_samples"]
        or identity["git_commit"] != protocol["training_commit"]
        or identity["method"] != observed.method or identity["seed"] != observed.seed
    ):
        raise ValueError(f"Completion receipt does not match the report: {path}")
    if receipt["mixed_training_hardware"] is not False or receipt["formal_same_environment_eligible"] is not True:
        raise ValueError(f"Completion receipt is ineligible for a same-environment cohort: {path}")
    if receipt["ready_for_acceptance"] is not True or observed.warnings:
        raise ValueError(f"Completion receipt or report requires diagnosis before aggregation: {path}")

    runtime = receipt["evaluation_runtime"]
    recorded = {"gpu": runtime["gpu_name"], "torch": runtime["torch"], "cuda": runtime["cuda"]}
    if (runtime != identity["runtime"] or runtime["torchvision"] != protocol["evaluation_torchvision"]
            or any(value != protocol[f"{phase}_{name}"] for name, value in recorded.items()
                   for phase in ("training", "evaluation"))):
        raise ValueError(f"Receipt hardware or software disagrees with the report: {path}")

    expected_epoch = 1
    for segment in receipt["runtime_segments"]:
        first, last = segment["first_epoch"], segment["last_epoch"]
        if (type(first) is not int or type(last) is not int or first != expected_epoch
                or last < first or segment["runtime"] != runtime):
            raise ValueError(f"Inconsistent training runtime segments in {path}")
        expected_epoch = last + 1
    if expected_epoch != protocol["training_epochs"] + 1:
        raise ValueError(f"Runtime lineage does not cover all training epochs in {path}")


def _read(
    path: Path, key: RunKey, expected: int, *, kind: str = "",
    receipt: Path | None = None, require_runtime_lineage: bool = False,
):
    report_bytes = path.read_bytes()
    report = json.loads(report_bytes.decode("utf-8"))
    metadata, provenance = report["metadata"], report["provenance"]
    if (
        provenance["schema_version"] != 1 or provenance["dataset"] != "cifar10"
        or provenance["split"] != "test" or provenance["weights_source"] != "local"
    ):
        raise ValueError("Expected version 1 provenance for local CIFAR-10 test weights")
    if report["num_samples"] != expected:
        raise ValueError(f"Expected {expected} test samples")
    evaluation_commit = provenance["evaluation_commit"]
    training_commit = provenance["training_commit"]
    checkpoint_hash = provenance["checkpoint_sha256"]
    if (
        not _sha(evaluation_commit, 40) or evaluation_commit != metadata["git_commit"]
        or not _sha(training_commit, 40) or not _sha(checkpoint_hash, 64)
        or metadata["git_dirty"] is not False or provenance["training_git_dirty"] is not False
    ):
        raise ValueError("Training/evaluation SHA, clean source and checkpoint digest are required")

    config = metadata["config"]
    method, seed, setting = key
    ema = setting if isinstance(setting, bool) else None
    beta = setting if isinstance(setting, float) else None
    training_config, training = _check_weight_config(metadata, provenance, method, seed, beta)
    if config["model"] != training_config["model"]:
        raise ValueError("evaluation model differs from the training checkpoint")
    evaluation = config["evaluation"]
    norm = evaluation.get("norm", "Linf")
    if norm not in ("Linf", "L2"):
        raise ValueError("norm must be Linf or L2")
    l2 = norm == "L2"
    single = "fgm_l2" if l2 else "fgsm"
    budget = _number(evaluation.get("eps", 0.5 if l2 else 8 / 255), "epsilon", 0)
    if kind in ("l2", "ema") and training["epochs"] != 100:
        raise ValueError("Stage B ablations require the 100-epoch training schedule")
    if kind == "l2":
        if not l2 or budget != 0.5:
            raise ValueError("The L2 benchmark requires L2 epsilon 0.5")
        if method != "erm":
            validation = training_config["evaluation"]["validation_attack"]
            if any(attack.get("norm") != "L2" or attack.get("eps") != 0.5
                   for attack in (training["attack"], validation)):
                raise ValueError("The checkpoint training and validation attacks must use L2 epsilon 0.5")
    if ema is not None:
        if l2 or budget != 8 / 255:
            raise ValueError("The EMA comparison requires Linf epsilon 8/255")
        averaging = training.pop("ema", {})
        if averaging.get("enabled", False) is not ema or provenance.get("ema_weights_exported", False) is not ema:
            raise ValueError("EMA manifest, training setting and exported weights disagree")
        if ema and (averaging.get("decay") != 0.999 or averaging.get("warmup") is not True):
            raise ValueError("The EMA comparison requires decay 0.999 and warmup")
    if evaluation.get("autoattack") is not True or not _sha(provenance["autoattack_revision"], 40):
        raise ValueError("A pinned AutoAttack result is required")
    robust = report["robust_acc"]
    if set(robust) != {single, "pgd20", "autoattack"}:
        raise ValueError("Probe results do not match the declared Stage B benchmark")
    clean = _number(report["clean_acc"], "clean accuracy", 0, 1)
    metrics = {"clean_acc": clean, **{
        name: _number(robust[name], name, 0, 1) for name in (single, "pgd20", "autoattack")
    }}
    points = report["epsilon_curves"]["pgd20"]
    grid = tuple(_number(p["epsilon"], "curve epsilon", 0) for p in points)
    curve = [_number(p["robust_acc"], "curve accuracy", 0, 1) for p in points]
    if len(grid) < 2 or tuple(sorted(set(grid))) != grid or budget not in grid:
        raise ValueError("PGD-20 curve must have an ordered epsilon grid including the benchmark")
    if curve[grid.index(budget)] != metrics["pgd20"]:
        raise ValueError("PGD-20 curve and benchmark intensity disagree")
    if any(value > clean + 1e-8 for value in [*metrics.values(), *curve]):
        raise ValueError("Robust accuracy exceeds clean accuracy")
    checks = report["sanity_checks"]
    if (
        checks["perturbation_bounds"]["status"] != "PASS"
        or any(result["status"] not in ("PASS", "WARN") for result in checks.values())
    ):
        raise ValueError("A report failed the perturbation bounds or other diagnostics")
    warnings = tuple(name for name, result in checks.items() if result["status"] == "WARN")
    protocol = {
        "num_samples": expected, "evaluation_commit": evaluation_commit,
        "training_commit": training_commit, "norm": norm, "eps": budget,
        "alpha": _number(evaluation.get("alpha", 0.1 if l2 else 2 / 255), "alpha", 0),
        "restarts": evaluation.get("restarts", 1), "grid": grid,
        "large_eps": evaluation.get("large_eps", 5.0 if l2 else 0.5),
        "ece_bins": evaluation.get("ece_bins", 15),
        "autoattack_revision": provenance["autoattack_revision"],
        "autoattack_batch_size": evaluation.get("autoattack_batch_size", 128),
        "evaluation_batch_size": config["data"]["batch_size"],
        "evaluation_gpu": metadata["gpu_name"], "training_gpu": provenance["training_gpu_name"],
        "evaluation_torch": metadata["torch_version"], "evaluation_cuda": metadata["cuda_version"],
        "evaluation_torchvision": provenance["torchvision_version"],
        "training_torch": provenance["training_torch_version"],
        "training_cuda": provenance["training_cuda_version"],
        "model": config["model"], "training_data": training_config["data"],
        "optimizer": training_config["optimizer"], "scheduler": training_config.get("scheduler", {}),
        "training_epochs": training["epochs"], "use_amp": training.get("use_amp", True),
    }
    variant = {"training": training, "validation": training_config.get("evaluation", {})}
    observed = Observation(method, seed, beta, metrics, curve, warnings, ema)
    receipt = receipt or _archive_receipt(path)
    if receipt is not None:
        _check_runtime_lineage(receipt, hashlib.sha256(report_bytes).hexdigest(), observed, protocol, checkpoint_hash)
    elif require_runtime_lineage:
        raise ValueError("A completion receipt is required for runtime lineage")
    return observed, protocol, variant, checkpoint_hash


def read_cohort(manifest_path: Path, kind: str, expected_samples: int) -> Cohort:
    """Read exactly the declared runs and reject mixed or incomplete protocols."""
    if expected_samples < 1:
        raise ValueError("expected_samples must be positive")
    manifest = load_config(manifest_path)
    required = _identity_values(manifest, kind)
    require_runtime_lineage = manifest.get("require_runtime_lineage", False)
    if type(require_runtime_lineage) is not bool:
        raise ValueError("require_runtime_lineage must be true or false")
    erm_reference = None
    if kind == "l2":
        path = manifest_path.parent / manifest["erm_linf_report"]
        _, protocol, _, digest = _read(path, ("erm", manifest["required_seed"], None), expected_samples)
        if protocol["norm"] != "Linf":
            raise ValueError("The ERM reference report must use Linf")
        erm_reference = (protocol["training_commit"], digest)
    observations = {}
    hashes = set()
    variants = {}
    reference = None
    for row in manifest["runs"]:
        setting = _number(row["beta"], "beta", 0) if kind == "trades_beta" else None
        if kind == "ema":
            setting = row["ema"]
            if type(setting) is not bool:
                raise ValueError("EMA manifest entries must use true or false")
        key = (row["method"], row["seed"], setting)
        if type(row["seed"]) is not int or key not in required or key in observations:
            raise ValueError(f"Unexpected or duplicate run {key}")
        path = manifest_path.parent / row["report"]
        try:
            receipt = manifest_path.parent / row["completion_receipt"] if "completion_receipt" in row else None
            observed, protocol, variant, digest = _read(
                path, key, expected_samples, kind=kind, receipt=receipt,
                require_runtime_lineage=require_runtime_lineage,
            )
            if erm_reference is not None and observed.method == "erm":
                if (protocol["training_commit"], digest) != erm_reference:
                    raise ValueError("L2 ERM must reuse the checkpoint from the Linf ERM report")
            if reference is None:
                reference = protocol
            differing = [name for name in protocol if protocol[name] != reference[name]]
            if differing:
                raise ValueError(f"Mixed protocol: {', '.join(differing)}")
            if variant != variants.setdefault(observed.method, variant):
                raise ValueError("Training/validation settings differ within a method")
            if digest in hashes:
                raise ValueError("Checkpoint digest was reused by multiple runs")
            hashes.add(digest)
            observations[key] = observed
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    missing = [key for key in required if key not in observations]
    if missing or reference is None:
        raise ValueError(f"Missing runs: {missing}")
    return Cohort(reference, [observations[key] for key in required])


def run_report_cli(description: str, kind: str | None, write: Callable[[Cohort, Path], None]) -> None:
    parser = argparse.ArgumentParser(description=description)
    if kind is None:
        parser.add_argument("--kind", required=True, choices=("ema", "l2"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, default=10000)
    args = parser.parse_args()
    try:
        write(read_cohort(args.manifest, kind or args.kind, args.expected_samples), args.output_dir)
    except (KeyError, OSError, TypeError, ValueError, AttributeError, YAMLError) as exc:
        parser.error(str(exc))
