"""Headless reliability and sample visuals for CIFAR evaluation."""

from collections.abc import Mapping
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from adv_platform.evaluation.evaluator import Examples
from adv_platform.evaluation.schema import EpsilonPoint


def plot_robustness_curves(
    path: Path, curves: Mapping[str, list[EpsilonPoint]], *, norm: str = "Linf",
    title: str | None = None,
) -> None:
    """Write a 300-DPI comparison of robustness against pixel-space epsilon."""
    fig = Figure(figsize=(6.3, 4.1), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    scale = 1 if norm == "L2" else 255
    xlabel = "Pixel-space L2 epsilon" if norm == "L2" else "Pixel-space epsilon (1/255 units)"
    try:
        for label, points in curves.items():
            ordered = sorted(points, key=lambda item: item["epsilon"])
            if ordered:
                ax.plot(
                    [scale * item["epsilon"] for item in ordered],
                    [item["robust_acc"] for item in ordered],
                    marker="o", label=label,
                )
        ax.set(xlabel=xlabel, ylabel="Robust accuracy", ylim=(0, 1.02))
        if title:
            ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend()
        fig.savefig(path, dpi=300)
    finally:
        fig.clear()


def plot_examples(path: Path, examples: Examples, amplification: float = 10.0) -> None:
    """Plot clean pixels, gray-centered signed perturbation, and new predictions."""
    count = len(examples.labels)
    fig = Figure(figsize=(9, 2.7 * count), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(count, 3, squeeze=False)
    try:
        for index in range(count):
            clean, adv = examples.clean[index], examples.adversarial[index]
            delta = (0.5 + amplification * (adv - clean)).clamp(0, 1)
            clean_conf, clean_pred = examples.clean_logits[index].float().softmax(0).max(0)
            adv_conf, adv_pred = examples.adversarial_logits[index].float().softmax(0).max(0)
            label = examples.labels[index].item()
            panels = (
                (clean, f"Clean | true={label}, pred={clean_pred.item()} ({clean_conf.item():.0%})"),
                (delta, f"Signed perturbation ×{amplification:g}"),
                (adv, f"Perturbed | pred={adv_pred.item()} ({adv_conf.item():.0%})"),
            )
            for ax, (image, caption) in zip(axes[index], panels):
                ax.imshow(image.float().permute(1, 2, 0).numpy())
                ax.set_title(caption, fontsize=10)
                ax.axis("off")
        fig.savefig(path, dpi=300)
    finally:
        fig.clear()
