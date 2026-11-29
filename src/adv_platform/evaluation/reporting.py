"""Save reproducible JSON and presentation-ready CSV and Markdown metrics."""

import csv
import json
from pathlib import Path

from adv_platform.evaluation.evaluator import Results
from adv_platform.evaluation.schema import EvaluationReport


def write_report(directory: str | Path, report: EvaluationReport, results: Results) -> Path:
    """Write report and summary files for clean and benchmark attack results."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "eval_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    methods = ["clean", *report["robust_acc"]]
    columns = ["method", "num_samples", "accuracy", "loss", "confidence", "ece",
               "seconds_per_sample", "seconds_per_batch", "peak_cuda_bytes"]
    markdown = [
        "| Method | Accuracy | Cross-entropy | Confidence | ECE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for method in methods:
            metrics = results.clean if method == "clean" else results.probes[method]
            accuracy = report["clean_acc"] if method == "clean" else report["robust_acc"][method]
            writer.writerow({
                **{key: metrics[key] for key in columns if key in metrics},
                "method": method, "num_samples": report["num_samples"], "accuracy": accuracy,
            })
            markdown.append(
                f"| {method} | {accuracy:.2%} | {metrics['loss']:.4f} | "
                f"{metrics['confidence']:.2%} | {metrics['ece']:.4f} |"
            )
    (directory / "summary.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8", newline="\n",
    )
    return report_path
