"""Summarize paired EMA ablations or the separate L2 CIFAR-10 benchmark."""

import csv
from itertools import groupby
from pathlib import Path

from adv_platform.evaluation.plotting import plot_robustness_curves
from adv_platform.evaluation.stage_b_reports import METHOD_LABELS, Cohort, run_report_cli


def _write_ema(cohort: Cohort, directory: Path) -> None:
    metrics = {"clean_acc": "Clean", "fgsm": "FGSM", "pgd20": "PGD-20", "autoattack": "AutoAttack"}
    markdown = [
        "# EMA ablation", "", f"{cohort.description} · seed {cohort.observations[0].seed}",
        "", "| Method | Metric | Baseline | EMA | Difference (pp) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    with (directory / "ema_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "seed", "metric", "baseline", "ema", "delta_pp"))
        for method, pair in groupby(cohort.observations, key=lambda row: row.method):
            baseline, averaged = pair
            for key, label in metrics.items():
                left, right = baseline.metrics[key], averaged.metrics[key]
                delta = (right - left) * 100
                writer.writerow((method, baseline.seed, key, left, right, f"{delta:.8f}"))
                markdown.append(f"| {METHOD_LABELS[method]} | {label} | {left:.2%} | {right:.2%} | {delta:+.2f} |")
    _write_markdown(directory / "ema_comparison.md", cohort, markdown)


def _write_l2(cohort: Cohort, directory: Path) -> None:
    keys = ("clean_acc", "fgm_l2", "pgd20", "autoattack")
    seed = cohort.observations[0].seed
    markdown = [
        "# L2 CIFAR-10 benchmark", "", f"{cohort.description} · seed {seed}", "",
        "ERM reuses the verified Linf ERM checkpoint. PGD-AT and TRADES use L2 training and validation.",
        "", "| Method | Clean | FGM-L2 | PGD-20 | AutoAttack |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    with (directory / "l2_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "seed", *keys))
        for row in cohort.observations:
            measures = [row.metrics[key] for key in keys]
            writer.writerow((row.method, seed, *measures))
            cells = " | ".join(f"{value:.2%}" for value in measures)
            markdown.append(f"| {METHOD_LABELS[row.method]} | {cells} |")
    _write_markdown(directory / "l2_comparison.md", cohort, markdown)
    curves = {METHOD_LABELS[row.method]: [
        {"epsilon": epsilon, "robust_acc": value}
        for epsilon, value in zip(cohort.protocol["grid"], row.curve, strict=True)
    ] for row in cohort.observations}
    plot_robustness_curves(
        directory / "l2_robustness_curves.png", curves, norm="L2",
        title=f"CIFAR-10 test · {cohort.protocol['num_samples']:,} images · seed {seed} · PGD-20",
    )


def _write_markdown(path: Path, cohort: Cohort, markdown: list[str]) -> None:
    warnings = []
    for row in cohort.observations:
        if row.warnings:
            label = METHOD_LABELS[row.method]
            if row.ema is not None:
                label += " (EMA)" if row.ema else " (baseline)"
            warnings.append(f"- {label} — {', '.join(row.warnings)}")
    if warnings:
        markdown.extend(["", "## Diagnostics to review", "", *warnings])
    path.write_text("\n".join(markdown) + "\n", encoding="utf-8", newline="\n")


def _write(cohort: Cohort, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    writer = _write_l2 if cohort.protocol["norm"] == "L2" else _write_ema
    writer(cohort, directory)


if __name__ == "__main__":
    run_report_cli(__doc__, None, _write)
