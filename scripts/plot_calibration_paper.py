"""Draw paper figures directly from the verified numeric tables."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as FigurePath

MODELS = {"M1": "ERM", "M2": "PGD-AT", "M3": "TRADES", "M4": "PGD-AT", "M5": "TRADES"}
METHODS = {"uncalibrated": ("Uncalibrated", "#555C67"), "clean_ts": ("Clean-TS", "#C45336"),
           "mix_ts": ("Mix-TS", "#328784"), "margin_only": ("Margin-only", "#69528A"),
           "stability_only": ("Stability-only", "#947536"), "ms_ts": ("MS-TS", "#215D9C")}
DOMAINS = {"clean": "Clean", "clean_aa_prefix": "Clean, matched prefix",
           "pgd20_native": "PGD-20", "autoattack_native": "AutoAttack"}
GROUPS = (("M2", "M3"), ("M4", "M5"))
LINE_STYLES = {"uncalibrated": "-", "clean_ts": "--", "mix_ts": "-.",
               "margin_only": ":", "ms_ts": (0, (5, 1.5, 1, 1.5))}
FIGURE_WIDTH = 7.15


def read(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def config():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "legend.frameon": False})


def panel(axis, letter, title):
    axis.set_title(f"{letter}  {title}", loc="left", fontweight="bold", pad=8)


def save(fig, output, name, comparable=None):
    fig.canvas.draw()
    if comparable is not None:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, axes=np.asarray(comparable).ravel().tolist(),
                                          json_out=output / f"{name}.alignment.json")
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=300)
    fig.savefig(output / f"{name}.svg")
    plt.close(fig)


def diagnostic(sweeps, scores, output):
    fig, axes = plt.subplots(1, 3 if scores else 2, figsize=(FIGURE_WIDTH, 2.95))
    fig.subplots_adjust(left=.085, right=.985, bottom=.21, top=.75, wspace=.55)
    for axis, norm, ids, letter in zip(axes, ("Linf", "L2"), (("M1", "M2", "M3"), ("M1", "M4", "M5")), "ab"):
        for model, color in zip(ids, ("#777E88", "#215D9C", "#C45336")):
            points = sorted((r for r in sweeps if r["model"] == model and r["norm"] == norm
                             and r["group"] != "Colab"), key=lambda x: float(x["epsilon"]))
            scale = 255 if norm == "Linf" else 1
            axis.plot([float(r["epsilon"]) * scale for r in points],
                      [100 * float(r["gap"]) for r in points], "o-", ms=3,
                      color=color, label=MODELS[model])
        axis.axhline(0, lw=.55, color="#8993A0", ls="--")
        axis.set_xlabel("Budget (1/255)" if norm == "Linf" else r"Budget (pixel $L_2$)")
        if norm == "Linf":
            axis.set_xticks([0, 2, 4, 8, 12, 16])
        axis.set_ylabel("Signed gap (pp)")
        axis.set_ylim(-23, 105)
        panel(axis, letter, r"$L_\infty$ PGD-20" if norm == "Linf" else r"$L_2$ PGD-20")
    first, second = (axis.get_position() for axis in axes[:2])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=3,
               bbox_to_anchor=((first.x0 + second.x1) / 2, .99), fontsize=7.5)
    if scores:
        axis = axes[2]
        index = {(r["model"], r["domain"], r["method"]): float(r["ece"]) for r in scores}
        domains = ["clean", "pgd20_native"]
        if all((m, "autoattack_native", "clean_ts") in index for m in ("M2", "M3", "M4", "M5")):
            domains = ["clean_aa_prefix", "autoattack_native"] if ("M2", "clean_aa_prefix", "clean_ts") in index else ["clean", "autoattack_native"]
        for idx, domain in enumerate(domains):
            scores = [100 * (index[m, domain, "clean_ts"] - index[m, domain, "uncalibrated"])
                      for m in ("M2", "M3", "M4", "M5")]
            axis.bar(np.arange(4) + (idx-.5)*.34, scores, .34,
                     label="Clean" if idx == 0 else DOMAINS[domain], color=("#328784", "#805B9F")[idx])
        axis.axhline(0, lw=.65, color="#717987")
        axis.set_xticks(range(4), ("M2", "M3", "M4", "M5"))
        axis.set_ylabel("ECE change (pp)")
        position = axis.get_position()
        fig.legend(*axis.get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=((position.x0 + position.x1) / 2, .99),
                   ncols=2, fontsize=7.5, handlelength=1.2, columnspacing=.75)
        panel(axis, "c", "Clean-TS transfer")
    save(fig, output, "figure1_diagnosis", axes)


def pipeline(output):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.8))
    fig.subplots_adjust(left=.01, right=.99, bottom=.035, top=.96)
    ax.axis("off")
    for x0, x1, y0, y1, label, offline in (
        (.025, .205, .53, .71, "Input $x$\nFixed classifier", False),
        (.277, .493, .64, .82, "Top-two margin\nfrom logits $z$", False),
        (.277, .493, .39, .57, "4 Gaussian probes\nSame classifier", False),
        (.563, .764, .53, .71, "Standardize features\nPredict $T(x)>0$", False),
        (.835, .979, .53, .71, r"Softmax$(z/T(x))$" + "\nFixed top-1", False),
        (.516, .811, .085, .25, "Offline fitting\nClean + native PGD-10", True),
    ):
        ax.add_patch(FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, transform=ax.transAxes,
            boxstyle="round,pad=0,rounding_size=.015", linewidth=.8,
            facecolor="#FAF3E7" if offline else "#F0F5FA",
            edgecolor="#98743A" if offline else "#8098B4", linestyle="--" if offline else "-",
        ))
        ax.text((x0+x1)/2, (y0+y1)/2, label, transform=ax.transAxes,
                ha="center", va="center", fontsize=8)
    for start, end in (
        ((.215, .664), (.267, .729)), ((.215, .574), (.267, .480)),
        ((.503, .729), (.553, .666)), ((.503, .480), (.553, .574)),
        ((.774, .62), (.825, .62)), ((.664, .273), (.664, .509)),
    ):
        offline = start[0] == end[0]
        ax.annotate("", xy=end, xytext=start, xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>", lw=.85, shrinkA=0, shrinkB=0,
                                    color="#98743A" if offline else "#486782",
                                    linestyle="--" if offline else "-"))
    jump = FigurePath([(.115, .729), (.115, .931), (.906, .931), (.906, .733)])
    ax.add_patch(FancyArrowPatch(path=jump, arrowstyle="-|>", mutation_scale=9,
                                color="#486782", lw=.85, transform=ax.transAxes))
    ax.text(.515, .967, "Original logits $z$", transform=ax.transAxes,
            ha="center", va="center", fontsize=8, color="#35526E")
    save(fig, output, "figure2_protocol")


def curves(reliability, risk, output):
    plotted = ("uncalibrated", "clean_ts", "mix_ts", "margin_only", "ms_ts")
    conditions = {row["domain"] for row in reliability if row["model"] == "M2"}
    domains = (("clean_aa_prefix" if "clean_aa_prefix" in conditions else "clean"),
               ("autoattack_native" if "autoattack_native" in conditions else "pgd20_native"))
    fig, axes = plt.subplots(2, 4, figsize=(FIGURE_WIDTH, 4.9))
    fig.subplots_adjust(left=.08, right=.975, bottom=.225, top=.88, wspace=.72, hspace=1.04)
    row_titles = (r"M2 · PGD-AT $L_\infty$", r"M5 · TRADES $L_2$")
    indices = {(r["model"], r["domain"], r["method"], r["coverage"]): float(r["risk"]) for r in risk}
    for row_index, model in enumerate(("M2", "M5")):
        title_y = axes[row_index, 0].get_position().y1 + .081
        fig.text(.08, title_y, row_titles[row_index],
                 fontweight="bold", fontsize=9)
        for col_index, domain in enumerate(domains):
            first, second = axes[row_index, 2 * col_index:2 * col_index + 2]
            first.plot([0, 1], [0, 1], "--", color="#B5BBC3", lw=.75)
            second.axhline(0, color="#6B7079", ls="-", lw=.7, zorder=0)
            artists = []
            for name in plotted:
                label, color = METHODS[name]
                bins = [row for row in reliability if (row["model"], row["domain"], row["method"]) ==
                        (model, domain, name)]
                points = [row for row in risk if (row["model"], row["domain"], row["method"]) ==
                          (model, domain, name) and float(row["coverage"]) >= .05]
                confidence = [float(row["confidence"]) for row in bins]
                accuracy = [float(row["accuracy"]) for row in bins]
                marker_area = np.clip(np.sqrt([int(row["count"]) for row in bins]), 2, 35)
                artists.extend(first.plot(confidence, accuracy, lw=.9, label=label,
                                          color=color, ls=LINE_STYLES[name]))
                first.scatter(confidence, accuracy, s=marker_area, color=color, linewidth=0)
                if name != "uncalibrated":
                    second.plot([float(row["coverage"]) for row in points],
                                [100 * (float(row["risk"]) -
                                 indices[model, domain, "uncalibrated", row["coverage"]]) for row in points],
                                lw=.95, color=color, ls=LINE_STYLES[name])
            first.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025), xlabel="Confidence",
                      ylabel="Observed accuracy", xticks=(0, .5, 1), yticks=(0, .5, 1))
            second.set(xlim=(.05, 1.01), xlabel="Coverage", ylabel="Δ risk (pp)", xticks=(.1, .5, 1))
            second.locator_params(axis="y", nbins=4)
            domain_label = DOMAINS[domain].split(",")[0]
            panel(first, "aceg"[2*row_index+col_index], domain_label)
            panel(second, "bdfh"[2*row_index+col_index],
                  ("Clean" if col_index == 0 else "AA") + " Δ risk")
    fig.legend(handles=artists, loc="lower center", ncols=len(plotted),
               bbox_to_anchor=(.5, .072), fontsize=7.5)
    counts = [Line2D([], [], color="#626B78", marker="o", ls="none",
                     markersize=np.sqrt(np.clip(np.sqrt(n), 2, 35)), label=f"{n:,}")
              for n in (10, 100, 1000)]
    fig.legend(handles=counts, title="Images in bin", title_fontsize=7.5, loc="lower center",
               ncols=3, bbox_to_anchor=(.5, .004), fontsize=7.5, handletextpad=.1)
    save(fig, output, "figure3_curves", axes)


def sensitivity(scores, data, output):
    domains = ("clean", "pgd20_native", "autoattack_native")
    fig, grid = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 4.9), sharey=True)
    axes = grid.ravel()
    fig.subplots_adjust(left=.09, right=.985, top=.9, bottom=.17, wspace=.22, hspace=.73)
    methods = ("mix_ts", "margin_only", "stability_only", "ms_ts")
    colors = ("#505966", "#247C78", "#AD4A35")
    styles = (("-", "o"), ("--", "D"))
    panel(axes[0], "a", "Feature ablation")
    axes[0].set_xticks(range(4), ("Mix-TS", "Margin-only", "Stability-only", "MS-TS"), fontsize=7.5)
    settings = (
        ("sigma", "Noise scale", r"Noise scale $\sigma$", .02),
        ("repeats", "Noise repeats", "Probes $K$", 4),
        ("weight", "Mix weight", r"Adversarial weight $\lambda$", 1),
    )
    for i, (models, (style, marker)) in enumerate(zip(GROUPS, styles)):
        for j, (domain, color) in enumerate(zip(domains, colors)):
            x = np.arange(4) + (2 * j + i - 2.5) * .095
            ece = [100 * mean(float(r["ece"]) for r in scores if r["model"] in models and
                              r["method"] == method and r["domain"] == domain) for method in methods]
            axes[0].plot(x, ece, marker, ms=3.5, color=color, mfc=color if i == 0 else "white")
            for letter, axis, (parameter, title, label, default) in zip("bcd", axes[1:], settings):
                values = sorted({float(r["value"]) for r in data if r["parameter"] == parameter})
                by_value = [100 * mean(float(r["ece"]) for r in data if r["model"] in models and
                                       (r["domain"], r["parameter"], float(r["value"])) == (domain, parameter, v))
                            for v in values]
                axis.plot(values, by_value, marker=marker, ls=style, lw=1, ms=3.5,
                          color=color, mfc=color if i == 0 else "white")
                if i == 0 and j == 0:
                    axis.set_xticks(values, [f"{v:g}" for v in values])
                    axis.set_xlabel(label)
                    axis.axvline(default, lw=.65, color="#888F98", ls=":", zorder=0)
                    panel(axis, letter, title)
    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.set_ylabel("Mean ECE (pp)")
        axis.tick_params(labelleft=True)
    legend = [Line2D([], [], color=color, lw=1.25, label=DOMAINS[domain])
              for domain, color in zip(domains, colors)]
    legend.extend(Line2D([], [], color="#555C67", ls=style, marker=marker, ms=4,
                         mfc="#555C67" if i == 0 else "white", label=(r"$L_\infty$ group", r"$L_2$ group")[i])
                  for i, (style, marker) in enumerate(styles))
    fig.legend(handles=legend, loc="lower center", ncols=5, bbox_to_anchor=(.51, .012), fontsize=8)
    save(fig, output, "figure4_sensitivity", axes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config()
    scores = read(args.tables / "method_metrics.csv") if (args.tables / "method_metrics.csv").is_file() else []
    diagnostic(read(args.tables / "stage_b_epsilon.csv"), scores, args.output)
    pipeline(args.output)
    if scores:
        curves(read(args.tables / "reliability.csv"), read(args.tables / "risk_coverage.csv"), args.output)
        sensitivity(scores, read(args.tables / "sensitivity.csv"), args.output)
