"""Aggregate a complete, matched CIFAR-10 seed cohort."""

import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from adv_platform.evaluation.stage_b_reports import METHOD_LABELS, METHODS, Cohort, run_report_cli

COLUMNS = ("estimate", "method", "reference", "seed", "n", "metric", "value", "mean", "std")


def _write(cohort: Cohort, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    methods = {method: [row for row in cohort.observations if row.method == method] for method in METHODS}
    metrics = list(cohort.observations[0].metrics)
    headers = " | ".join(metrics)
    align = " | ".join(["---:"] * len(metrics))
    n = len(methods[METHODS[0]])
    markdown = [
        "# CIFAR-10 matched-seed results", "", cohort.description,
        f"\nEach method has {n} seeds. SD is the sample standard deviation (ddof=1).",
        "", "## Per-seed results", "", f"| Method | Seed | {headers} |",
        f"| --- | ---: | {align} |",
    ]
    rows = []
    for observed in cohort.observations:
        markdown.append(
            f"| {METHOD_LABELS[observed.method]} | {observed.seed} | "
            + " | ".join(f"{value:.2%}" for value in observed.metrics.values()) + " |"
        )
        rows.extend(("per_seed", observed.method, "", observed.seed, "", m, v, "", "")
                    for m, v in observed.metrics.items())
    markdown.extend(["", "## Mean ± SD", "", f"| Method | n | {headers} |", f"| --- | ---: | {align} |"])
    for method, observations in methods.items():
        cells = []
        for metric in metrics:
            values = [row.metrics[metric] for row in observations]
            center, spread = mean(values), stdev(values)
            rows.append(("summary", method, "", "", n, metric, "", center, spread))
            cells.append(f"{center:.2%} ± {spread:.2%}")
        markdown.append(f"| {METHOD_LABELS[method]} | {n} | " + " | ".join(cells) + " |")

    markdown.extend([
        "", "## Paired differences (percentage points)", "",
        f"| Method minus reference | n | {headers} |", f"| --- | ---: | {align} |",
    ])
    for reference, method in combinations(METHODS, 2):
        cells = []
        for metric in metrics:
            values = []
            for baseline, observed in zip(methods[reference], methods[method], strict=True):
                delta = observed.metrics[metric] - baseline.metrics[metric]
                values.append(delta)
                rows.append(("paired_seed", method, reference, observed.seed, "", metric, delta, "", ""))
            center, spread = mean(values), stdev(values)
            rows.append(("paired_summary", method, reference, "", n, metric, "", center, spread))
            cells.append(f"{center * 100:+.2f} ± {spread * 100:.2f}")
        markdown.append(
            f"| {METHOD_LABELS[method]} − {METHOD_LABELS[reference]} | {n} | "
            + " | ".join(cells) + " |"
        )
    warnings = [f"- {item.method} s{item.seed}: {', '.join(item.warnings)}"
                for item in cohort.observations if item.warnings]
    if warnings:
        markdown.extend(["", "## Diagnostics to review", "", *warnings])
    (directory / "multiseed_table.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8", newline="\n",
    )
    with (directory / "multiseed_table.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    _plot(cohort, methods, directory / "multiseed_robustness_curves.png")


def _plot(cohort: Cohort, methods: dict, path: Path) -> None:
    fig = Figure(figsize=(7, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    l2 = cohort.protocol["norm"] == "L2"
    x = [epsilon * (1 if l2 else 255) for epsilon in cohort.protocol["grid"]]
    for method, observations in methods.items():
        grouped = zip(*(obs.curve for obs in observations), strict=True)
        statistics = [(mean(values), stdev(values)) for values in grouped]
        line, = ax.plot(x, [center for center, _ in statistics], "o-", label=METHOD_LABELS[method])
        ax.fill_between(x, [max(0, center - sd) for center, sd in statistics],
                        [min(1, center + sd) for center, sd in statistics],
                        alpha=0.18, color=line.get_color())
    ax.set(title=f"CIFAR-10 PGD-20 · {cohort.protocol['num_samples']} images · mean ± 1 SD",
           xlabel="Pixel-space L2 epsilon" if l2 else "Pixel-space epsilon (1/255 units)",
           ylabel="Robust accuracy", ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend()
    try:
        fig.savefig(path, dpi=300)
    finally:
        fig.clear()


if __name__ == "__main__":
    run_report_cli(__doc__, "multiseed", _write)
