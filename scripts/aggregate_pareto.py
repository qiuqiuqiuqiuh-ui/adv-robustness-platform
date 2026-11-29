"""Summarize the measured Clean–AutoAttack tradeoff across TRADES beta values."""

import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from adv_platform.evaluation.stage_b_reports import Cohort, run_report_cli


def _nondominated(points: list[tuple[float, float]]) -> list[bool]:
    """Keep tied observations and reject points dominated on both objectives."""
    return [
        not any(a >= clean and b >= robust and (a > clean or b > robust) for a, b in points)
        for clean, robust in points
    ]


def _write(cohort: Cohort, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    observations = cohort.observations
    seed = observations[0].seed
    points = [(row.metrics["clean_acc"], row.metrics["autoattack"]) for row in observations]
    frontier = _nondominated(points)
    markdown = [
        "# TRADES beta sweep", "", f"{cohort.description} · seed {seed}",
        "", "The frontier contains the nondominated measured points. Both accuracies are maximized.",
        "", "| Beta | Clean | AutoAttack | Nondominated |", "| ---: | ---: | ---: | --- |",
    ]
    with (directory / "trades_beta_pareto.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("beta", "seed", "clean_acc", "autoattack", "nondominated"))
        for row, (clean, robust), selected in zip(observations, points, frontier, strict=True):
            writer.writerow((row.beta, seed, clean, robust, selected))
            markdown.append(f"| {row.beta:g} | {clean:.2%} | {robust:.2%} | {'yes' if selected else 'no'} |")
    warnings = [f"- β={row.beta:g}: {', '.join(row.warnings)}" for row in observations if row.warnings]
    if warnings:
        markdown.extend(["", "## Diagnostics to review", "", *warnings])
    (directory / "trades_beta_pareto.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8", newline="\n",
    )

    fig = Figure(figsize=(6.5, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    line = sorted({point for point, selected in zip(points, frontier, strict=True) if selected})
    ax.plot([point[0] for point in line], [point[1] for point in line], "o-",
            label="Nondominated")
    dominated = [point for point, selected in zip(points, frontier, strict=True) if not selected]
    if dominated:
        ax.scatter(*zip(*dominated, strict=True), label="Dominated", color="#7b8190")
    labels: dict[tuple[float, float], list[str]] = {}
    for row, point in zip(observations, points, strict=True):
        labels.setdefault(point, []).append(f"{row.beta:g}")
    for point, betas in labels.items():
        ax.annotate("β=" + ", ".join(betas), point, xytext=(5, 5), textcoords="offset points")
    ax.margins(x=0.2, y=0.2)
    ax.set(title=f"TRADES {cohort.protocol['norm']} beta sweep · seed {seed}",
           xlabel="Clean accuracy", ylabel="AutoAttack robust accuracy")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend()
    try:
        fig.savefig(directory / "trades_beta_pareto.png", dpi=300)
    finally:
        fig.clear()


if __name__ == "__main__":
    run_report_cli(__doc__, "trades_beta", _write)
