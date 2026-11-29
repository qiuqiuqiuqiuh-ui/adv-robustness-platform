"""Aggregate the three CIFAR-10 benchmark reports into a table and curve."""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import cast

from adv_platform.evaluation.plotting import plot_robustness_curves
from adv_platform.evaluation.schema import EvaluationReport

RUNS = (
    ("erm", "cifar10_erm", "Standard ERM"),
    ("pgd_at", "cifar10_pgd_at", "PGD-AT"),
    ("trades", "cifar10_trades", "TRADES"),
)
METRICS = ("clean_acc", "fgsm", "pgd20", "autoattack")


def _accuracy(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Accuracy must be a number in [0, 1], got {value!r}")
    return float(value)


def _read_report(path: Path, method: str) -> EvaluationReport:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        config = report["metadata"]["config"]
        if config["training"]["method"] != method:
            raise ValueError(f"Expected the {method!r} training method")
        if type(report["num_samples"]) is not int or report["num_samples"] < 1:
            raise ValueError("num_samples must be a positive integer")
        clean = _accuracy(report["clean_acc"])
        robust = report["robust_acc"]
        if not {"fgsm", "pgd20"} <= robust.keys():
            raise ValueError("FGSM and PGD-20 results are required")
        if bool(config["evaluation"].get("autoattack", False)) != ("autoattack" in robust):
            raise ValueError("AutoAttack result and evaluation configuration disagree")
        if any(_accuracy(value) > clean + 1e-8 for value in robust.values()):
            raise ValueError("Robust accuracy exceeds clean accuracy")
        if report["sanity_checks"]["perturbation_bounds"]["status"] != "PASS":
            raise ValueError("Perturbation bounds must pass")
        curve = report["epsilon_curves"]["pgd20"]
        grid = [point["epsilon"] for point in curve]
        if (
            len(grid) < 2 or grid != sorted(set(grid))
            or any(not math.isfinite(eps) or eps < 0 for eps in grid)
        ):
            raise ValueError("PGD-20 requires a sorted grid of distinct, finite epsilon values")
        if any(_accuracy(point["robust_acc"]) > clean + 1e-8 for point in curve):
            raise ValueError("Curve robustness exceeds clean accuracy")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return cast(EvaluationReport, report)


def _protocol(report: EvaluationReport) -> dict[str, object]:
    metadata = report["metadata"]
    config = metadata["config"]["evaluation"]
    return {
        "num_samples": report["num_samples"],
        "git_commit": metadata["git_commit"],
        "seed": metadata["seed"],
        "eps": float(config.get("eps", 8 / 255)),
        "alpha": float(config.get("alpha", 2 / 255)),
        "restarts": config.get("restarts", 1),
        "batch_size": metadata["config"]["data"].get("batch_size"),
        "autoattack": "autoattack" in report["robust_acc"],
        "autoattack_batch_size": config.get("autoattack_batch_size", 128),
        "epsilon_grid": [point["epsilon"] for point in report["epsilon_curves"]["pgd20"]],
    }


def aggregate_results(
    reports_dir: Path, output_dir: Path, *, expected_samples: int | None = None
) -> None:
    """Write Markdown, CSV, and PNG for three reports with a shared evaluation protocol."""
    reports = {
        name: _read_report(reports_dir / run / "eval_report.json", method)
        for method, run, name in RUNS
    }
    reference = _protocol(reports["Standard ERM"])
    if expected_samples is not None and reference["num_samples"] != expected_samples:
        raise ValueError(f"Expected {expected_samples} samples per model")
    for name, report in reports.items():
        observed = _protocol(report)
        differing = [key for key, value in reference.items() if observed[key] != value]
        if differing:
            raise ValueError(f"{name} evaluation protocol differs in {', '.join(differing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    title = (
        f"CIFAR-10 · {reference['num_samples']} samples per model · "
        f"L∞ ε = {float(reference['eps']):.8g} · seed {reference['seed']}"
    )
    markdown = [
        title, "",
        "| Model | Clean | FGSM | PGD-20 | AutoAttack |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    columns = ("model", "method", "num_samples", "seed", "epsilon",
               *METRICS, "git_commit", "checkpoint")
    with (output_dir / "comparison_table.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for method, _, name in RUNS:
            report = reports[name]
            robust = report["robust_acc"]
            values = {metric: robust.get(metric) for metric in METRICS if metric != "clean_acc"}
            values["clean_acc"] = report["clean_acc"]
            writer.writerow({
                "model": name, "method": method, "num_samples": report["num_samples"],
                "seed": reference["seed"], "epsilon": reference["eps"],
                "git_commit": reference["git_commit"], "checkpoint": report["checkpoint"],
                **values,
            })
            cells = [f"{values[key]:.2%}" if values[key] is not None else "—" for key in METRICS]
            markdown.append(f"| {name} | {' | '.join(cells)} |")
    (output_dir / "comparison_table.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8", newline="\n",
    )
    plot_robustness_curves(
        output_dir / "robustness_curves.png",
        {name: report["epsilon_curves"]["pgd20"] for name, report in reports.items()},
    )


def main() -> None:
    """Aggregate the standard Drive report-directory layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-samples", type=int)
    args = parser.parse_args()
    try:
        aggregate_results(
            args.reports_dir, args.output_dir or args.reports_dir,
            expected_samples=args.expected_samples,
        )
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
