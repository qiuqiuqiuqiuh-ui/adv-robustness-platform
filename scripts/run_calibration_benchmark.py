"""Fit on paired validation caches and score fixed test caches on CPU."""

import argparse
import json
from pathlib import Path

import torch
from paper_v1_evidence import read_json, sha256, write_csv

from adv_platform.evaluation.calibration import (
    ValidationCache,
    ValidationSplit,
    calibration_metrics,
    fit_calibrator,
)

METHODS = ("uncalibrated", "clean_ts", "adv_ts", "mix_ts", "margin_only", "stability_only", "ms_ts")
DOMAIN_ORDER = ("clean", "fgsm", "fgm_l2", "pgd20_native", "autoattack_native",
                "transfer_pgd20", "cross_norm_pgd20")
DEFAULT = (0.02, 4, 1.0)


def instability(data, sigma, repeats):
    return data["instability_samples"][f"sigma_{sigma:.2f}"][:, :repeats].mean(1)


def read_cache(directory: Path, model: str, split: str, domain: str):
    path = directory / model / split / domain
    meta = read_json(path / "manifest.json")
    if (meta["schema_version"], meta["model_id"], meta["split"], meta["domain"],
        meta["training_seed"], meta["source_partition"]) != (
        1, model, split, domain, 42, "cifar10/train" if split == "val" else "cifar10/test",
    ):
        raise ValueError(f"Cache identity mismatch: {path}")
    if sha256(path / "values.pt") != meta["sha256"]:
        raise ValueError(f"Cache digest mismatch: {path}")
    data = torch.load(path / "values.pt", weights_only=True, map_location="cpu")
    ids, labels, logits = data["sample_ids"], data["labels"], data["logits"]
    n = meta["n"]
    if (ids.shape != (n,) or ids.dtype != torch.int64 or labels.shape != (n,)
        or labels.dtype != torch.int64 or logits.shape != (n, 10) or logits.dtype != torch.float32):
        raise ValueError(f"Cache tensor shape or dtype mismatch: {path}")
    if split == "test" and not torch.equal(ids, torch.arange(n)):
        raise ValueError(f"Expected official test prefix: {path}")
    for key in ("sigma_0.01", "sigma_0.02", "sigma_0.04"):
        replicates = data["instability_samples"][key]
        if replicates.shape != (n, 4) or replicates.dtype != torch.float32:
            raise ValueError(f"Bad instability shape or dtype: {path}")
        if not ((replicates >= 0) & (replicates <= 1)).all() or not torch.equal(
            replicates.mean(1), data["instability"][key],
        ):
            raise ValueError(f"Bad instability values: {path}")
    return meta, data


def fit(method, validation, clean, adv, sigma, repeats, weight):
    if method == "uncalibrated":
        return None

    def cache(item, domain):
        return ValidationCache(validation.source_partition, "val", domain, item["logits"],
                               item["labels"], item["sample_ids"], instability(item, sigma, repeats))

    return fit_calibrator(
        method, validation=validation, adversarial_weight=weight,
        clean=cache(clean, "clean") if method != "adv_ts" else None,
        adversarial=cache(adv, "pgd10") if method != "clean_ts" else None,
    )


def transform(calibrator, data, sigma, repeats):
    logits = data["logits"]
    if calibrator is None:
        return logits
    output = calibrator.transform(logits, instability(data, sigma, repeats))
    if not torch.equal(logits.argmax(1), output.argmax(1)):
        raise ValueError("Top-1 changed after positive scaling")
    return output


def series(logits, labels, base):
    probabilities = logits.double().softmax(dim=1)
    predictions = logits.argmax(1)
    confidence = probabilities.gather(1, predictions[:, None]).squeeze(1)
    correct = predictions == labels
    bins = (confidence * 15).long().clamp_max(14)
    reliability = []
    for number in range(15):
        part = bins == number
        if part.any():
            reliability.append({**base, "bin": number, "count": int(part.sum()),
                                "confidence": confidence[part].mean().item(),
                                "accuracy": correct[part].double().mean().item()})
    order = confidence.argsort(descending=True)
    _, counts = confidence[order].unique_consecutive(return_counts=True)
    cumulative = (~correct[order]).double().cumsum(0)
    cumulative_at_end = cumulative[counts.cumsum(0) - 1]
    errors = torch.diff(cumulative_at_end, prepend=cumulative.new_zeros(1))
    cumulative_expected = (errors / counts).repeat_interleave(counts).cumsum(0)
    cover = torch.arange(1, len(labels) + 1)
    risk = cumulative_expected / cover
    indices = torch.linspace(0, len(labels) - 1, min(len(labels), 160), dtype=torch.int64)
    risks = [{**base, "coverage": (index + 1) / len(labels), "risk": risk[index].item()}
             for index in indices.tolist()]
    return reliability, risks


def sensitivity_cases():
    for name, candidates in (("sigma", (0.01, 0.02, 0.04)), ("repeats", (1, 2, 4)),
                             ("weight", (0.5, 1.0, 2.0))):
        index = ("sigma", "repeats", "weight").index(name)
        for value in candidates:
            settings = list(DEFAULT)
            settings[index] = value
            yield name, value, settings


def benchmark(directory: Path, output: Path, model_ids: list[str]) -> None:
    metrics, timing, cases, reliability, risks, fitting = [], [], [], [], [], []
    validation = ValidationSplit.cifar10(seed=42)
    for model in model_ids:
        source, clean = read_cache(directory, model, "val", "clean")
        adv_meta, adv = read_cache(directory, model, "val", "pgd10_native")
        expected_weight = source["checkpoint_sha256"]
        norm = adv_meta["attack_config"]["norm"]
        if (
            adv_meta["checkpoint_sha256"] != expected_weight
            or adv_meta["attack_config"]["steps"] != 10
            or tuple(clean["sample_ids"].tolist()) != validation.indices
            or not torch.equal(adv["sample_ids"], clean["sample_ids"])
            or not torch.equal(adv["labels"], clean["labels"])
        ):
            raise ValueError(f"Validation pairing, provenance, or PGD-10 invalid for {model}")
        all_methods = {method: fit(method, validation, clean, adv, *DEFAULT) for method in METHODS}
        fit_cases = [(name, value, settings, fit("ms_ts", validation, clean, adv, *settings))
                     for name, value, settings in sensitivity_cases()]
        for method, calibrator in all_methods.items():
            temperatures = (torch.ones(len(clean["labels"])) if calibrator is None else
                            calibrator.temperatures(clean["logits"], instability(clean, *DEFAULT[:2])))
            fitting.append({"model": model, "norm": norm, "method": method,
                            "train_clean_temperature_mean": temperatures.mean().item(),
                            "coefficients": (calibrator.coefficients.tolist() if calibrator else []),
                            "feature_mean": (calibrator.feature_mean.tolist()
                                             if calibrator and calibrator.feature_mean is not None else []),
                            "feature_scale": (calibrator.feature_scale.tolist()
                                              if calibrator and calibrator.feature_scale is not None else [])})
        tests = {domain: read_cache(directory, model, "test", domain) for domain in DOMAIN_ORDER
                 if (directory / model / "test" / domain / "manifest.json").is_file()}
        no_attack = tests["clean"][1]
        for domain, (meta, data) in tests.items():
            n = len(data["labels"])
            if not torch.equal(data["labels"], no_attack["labels"][:n]) or meta["checkpoint_sha256"] != expected_weight:
                raise ValueError(f"Inconsistent held-out pairing or weights for {model}/{domain}")
            timing.append({"model": model, "domain": domain, "n": n, "device": meta["gpu_name"] or meta["device"],
                           "base_ms_per_image": 1000 * meta["base_forward_seconds"] / n,
                           "joint_12_neighbor_ms_per_image": 1000 * meta["joint_12_neighbor_seconds"] / n})
        if "autoattack_native" in tests:
            n_aa = tests["autoattack_native"][0]["n"]
            if n_aa < len(no_attack["labels"]):
                for domain in ("clean", "pgd20_native"):
                    if domain in tests:
                        meta, data = tests[domain]
                        tests[domain + "_aa_prefix"] = (meta, {
                            **{key: data[key][:n_aa] for key in ("logits", "labels", "sample_ids")},
                            "instability_samples": {key: value[:n_aa] for key, value in
                                                    data["instability_samples"].items()},
                        })
        for domain, (_, data) in tests.items():
            identity = {"model": model, "norm": norm, "domain": domain, "n": len(data["labels"])}
            for method, calibrator in all_methods.items():
                output_logits = transform(calibrator, data, *DEFAULT[:2])
                row = {**identity, "method": method}
                metrics.append({**row, **calibration_metrics(output_logits, data["labels"])})
                if (
                    model in ("M2", "M5")
                    and domain in ("clean_aa_prefix", "autoattack_native", "clean", "pgd20_native")
                    and method in ("uncalibrated", "clean_ts", "mix_ts", "margin_only", "ms_ts")
                ):
                    bins, curve = series(output_logits, data["labels"], row)
                    reliability.extend(bins)
                    risks.extend(curve)
            if domain in ("clean", "pgd20_native", "autoattack_native"):
                for parameter, value, settings, calibrator in fit_cases:
                    result = transform(calibrator, data, *settings[:2])
                    cases.append({**identity, "parameter": parameter, "value": value,
                                  **calibration_metrics(result, data["labels"])})
        print(f"{model}: scored {len(tests)} fixed test domains", flush=True)
    write_csv(output / "method_metrics.csv", metrics)
    write_csv(output / "inference_cost.csv", timing)
    write_csv(output / "sensitivity.csv", cases)
    write_csv(output / "reliability.csv", reliability)
    write_csv(output / "risk_coverage.csv", risks)
    (output / "fit_parameters.json").write_text(json.dumps(fitting, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=("M2", "M3", "M4", "M5"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    benchmark(args.cache, args.output, args.models)
