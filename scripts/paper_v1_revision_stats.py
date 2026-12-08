"""Reproduce the fixed-input statistics added during manuscript review."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from paper_v1_evidence import write_csv
from run_calibration_benchmark import DEFAULT, fit, instability, read_cache, transform

from adv_platform.evaluation.calibration import Calibrator, ValidationSplit, calibration_metrics

MODELS = ("M2", "M3", "M4", "M5")
METHODS = ("margin_only", "ms_ts")
REPLICATES = 2000
SEED = 20261204


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class FixedPredictions:
    def __init__(self, logits, labels):
        confidence, predictions = logits.double().softmax(1).max(1)
        confidence = confidence.numpy()
        correct = (predictions == labels).numpy()
        self.bucket = np.minimum((confidence * 15).astype(int), 14)
        self.residual = confidence - correct
        self.order = np.argsort(-confidence, kind="stable")
        self.starts = np.r_[0, np.flatnonzero(np.diff(confidence[self.order])) + 1]
        self.errors = ~correct[self.order]
        self.coverage_counts = np.arange(1, len(labels) + 1)

    def score(self, counts):
        ece = abs(np.bincount(self.bucket, weights=counts * self.residual, minlength=15)).sum()
        ranked_counts = counts[self.order]
        group_counts = np.add.reduceat(ranked_counts, self.starts)
        group_errors = np.add.reduceat(ranked_counts * self.errors, self.starts)
        present = group_counts > 0
        expected_errors = np.repeat(group_errors[present] / group_counts[present], group_counts[present])
        aurc = (np.cumsum(expected_errors) / self.coverage_counts).mean()
        return np.array([ece / len(counts), aurc])


def bootstrap(caches, tables, metrics):
    validation = ValidationSplit.cifar10(seed=42)
    predictions = []
    sample_ids = None
    for model in MODELS:
        _, clean = read_cache(caches, model, "val", "clean")
        _, adv = read_cache(caches, model, "val", "pgd10_native")
        _, test = read_cache(caches, model, "test", "autoattack_native")
        if sample_ids is not None and not torch.equal(sample_ids, test["sample_ids"]):
            raise ValueError(f"Test samples cannot be paired across checkpoints: {model}")
        sample_ids = test["sample_ids"]
        for method in METHODS:
            calibrator = fit(method, validation, clean, adv, *DEFAULT)
            scores = FixedPredictions(transform(calibrator, test, *DEFAULT[:2]), test["labels"])
            reference = metrics[model, "autoattack_native", method]
            np.testing.assert_allclose(
                scores.score(np.ones(len(sample_ids), dtype=int)),
                [float(reference[key]) for key in ("ece", "aurc")],
                rtol=0, atol=1e-12,
            )
            predictions.append(scores)

    n = len(sample_ids)

    def deltas(counts):
        scores = np.array([prediction.score(counts) for prediction in predictions])
        pairs = 100 * (scores[1::2] - scores[::2])
        return np.vstack((pairs, pairs.mean(axis=0)))

    point = deltas(np.ones(n, dtype=int))
    rng = np.random.default_rng(SEED)
    draws = np.array([deltas(np.bincount(rng.integers(n, size=n), minlength=n))
                      for _ in range(REPLICATES)])
    lower, upper = np.percentile(draws, [2.5, 97.5], axis=0)
    write_csv(tables / "autoattack_paired_bootstrap.csv", [
        dict(model=model, metric=metric, delta_pp=point[i, j], lower_95_pp=lower[i, j],
             upper_95_pp=upper[i, j], images=n, replicates=REPLICATES, seed=SEED)
        for i, model in enumerate((*MODELS, "macro"))
        for j, metric in enumerate(("ece", "aurc"))
    ])


def scalar_bounds(tables, metrics):
    clean, aa = "clean_aa_prefix", "autoattack_native"
    rows = []
    for model in MODELS:
        g_clean, g_aa = (float(metrics[model, domain, "uncalibrated"]["signed_gap"])
                         for domain in (clean, aa))
        lower = 100 * min(-g_clean, g_aa) if g_clean < 0 < g_aa else None
        for method in ("clean_ts", "adv_ts", "mix_ts"):
            ece_clean, ece_aa = (100 * float(metrics[model, domain, method]["ece"])
                                 for domain in (clean, aa))
            worst = max(ece_clean, ece_aa)
            if lower is not None and worst < lower - 1e-12:
                raise ValueError(f"Empirical ECE below conditional bound: {model} {method}")
            rows.append(dict(model=model, method=method, clean_ece_pp=ece_clean, aa_ece_pp=ece_aa,
                             worst_ece_pp=worst, conditional_lower_bound_pp=lower,
                             above_lower_bound_pp=None if lower is None else worst - lower))
    write_csv(tables / "scalar_bound_2k.csv", rows)


def noise_repeats(tables):
    rows = [row for row in read_csv(tables / "sensitivity.csv") if row["parameter"] == "repeats"]
    write_csv(tables / "noise_repeats_summary.csv", [
        dict(domain=domain, repeats=repeats, extra_forwards=repeats,
             **{f"mean_{key}_pp": 100 * mean(float(row[key]) for row in rows
                if row["domain"] == domain and int(float(row["value"])) == repeats)
                for key in ("ece", "aurc")})
        for domain in ("clean", "pgd20_native", "autoattack_native")
        for repeats in (1, 2, 4)
    ])


def temperature_diagnostics(caches, tables, metrics):
    """Describe frozen temperatures on paired clean and AutoAttack test images."""
    fitting = json.loads((tables / "fit_parameters.json").read_text(encoding="utf-8"))
    parameters = {(row["model"], row["method"]): row for row in fitting}
    rows = []
    for model in MODELS:
        fit_ms = parameters[model, "ms_ts"]
        mixed = Calibrator(torch.tensor(parameters[model, "mix_ts"]["coefficients"], dtype=torch.float64))
        ms = Calibrator(
            torch.tensor(fit_ms["coefficients"], dtype=torch.float64),
            torch.tensor(fit_ms["feature_mean"], dtype=torch.float64),
            torch.tensor(fit_ms["feature_scale"], dtype=torch.float64),
            ("margin", "stability"),
        )
        _, clean = read_cache(caches, model, "test", "clean")
        _, aa = read_cache(caches, model, "test", "autoattack_native")
        n = len(aa["sample_ids"])
        if any(not torch.equal(clean[key][:n], aa[key]) for key in ("sample_ids", "labels")):
            raise ValueError(f"Clean and AutoAttack images cannot be paired: {model}")
        mix_temperature = mixed.temperatures(aa["logits"]).mean().item()
        w0, w1, w2 = ms.coefficients.tolist()
        for domain, data in (("clean_aa_prefix", clean), ("autoattack_native", aa)):
            logits = data["logits"][:n]
            response = instability(data, *DEFAULT[:2])[:n]
            temperatures = ms.temperatures(logits, response)
            replay = calibration_metrics(ms.transform(logits, response), data["labels"][:n])
            for metric in ("ece", "aurc"):
                np.testing.assert_allclose(replay[metric], float(metrics[model, domain, "ms_ts"][metric]),
                                           atol=1e-12, rtol=0)
            top_two = logits.double().topk(2, dim=1).values
            margin = top_two[:, 0] - top_two[:, 1]
            mistakes = logits.argmax(1) != data["labels"][:n]
            row = dict(model=model, domain=domain, n=n, w0=w0, w_margin=w1, w_response=w2,
                       mix_temperature=mix_temperature, wrong_count=int(mistakes.sum()),
                       wrong_margin_median=float(margin[mistakes].quantile(.50)),
                       correct_margin_median=float(margin[~mistakes].quantile(.50)))
            for name, series in (("temperature", temperatures), ("margin", margin),
                                 ("response", response.double())):
                q1, median, q3 = series.quantile(series.new_tensor([.25, .5, .75])).tolist()
                row.update({f"{name}_mean": series.mean().item(), f"{name}_sd": series.std().item(),
                            f"{name}_q1": q1, f"{name}_median": median, f"{name}_q3": q3})
            rows.append(row)
    write_csv(tables / "temperature_diagnostics.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caches", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    metrics = {(r["model"], r["domain"], r["method"]): r
               for r in read_csv(args.tables / "method_metrics.csv")}
    bootstrap(args.caches, args.tables, metrics)
    scalar_bounds(args.tables, metrics)
    noise_repeats(args.tables)
    temperature_diagnostics(args.caches, args.tables, metrics)


if __name__ == "__main__":
    main()
