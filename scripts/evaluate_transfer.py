"""Evaluate a matrix of local CIFAR-10 checkpoints using paired PGD-20 probes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from adv_platform.attacks import build_attack
from adv_platform.evaluation.pipeline import _load_test
from adv_platform.evaluation.transfer import TransferReport, evaluate_transfer_matrix
from adv_platform.models.resnet_cifar import build_model
from adv_platform.utils.checkpoint import experiment_metadata, load_checkpoint
from adv_platform.utils.config import load_config, resolve_device


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def _write_artifacts(directory: Path, report: TransferReport, provenance: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transfer_report.json").write_text(
        json.dumps({**report, **provenance}, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    names = report["models"]
    scores = report["transfer_robust_acc"]
    asr = report["transfer_asr"]
    with (directory / "transfer_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "surrogate", "target", "num_samples", "target_clean_correct", "robust_correct",
            "transfer_robust_acc", "transfer_asr",
        ])
        for source in names:
            for target in names:
                writer.writerow([
                    source, target, report["num_samples"], report["clean_correct"][target],
                    report["robust_correct"][source][target], scores[source][target],
                    asr[source][target],
                ])

    markdown = ["Rows are surrogate models. Columns are targets. Diagonal is white-box PGD-20."]
    figure = Figure(figsize=(max(8, 2.5 * len(names)), max(4, 1.1 * len(names))), layout="constrained")
    FigureCanvasAgg(figure)
    for ax, (title, metric) in zip(figure.subplots(1, 2), (
        ("Robust accuracy", scores), ("Conditional attack success", asr),
    )):
        values = [[metric[source][target] for target in names] for source in names]
        image = ax.imshow(np.asarray(values, dtype=float), vmin=0, vmax=1, cmap="Blues")
        ax.set(title=title, xlabel="Target", ylabel="Surrogate",
               xticks=range(len(names)), yticks=range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_yticklabels(names)
        for row, observations in enumerate(values):
            for column, value in enumerate(observations):
                ax.text(column, row, _percent(value), ha="center", va="center",
                        color="white" if value is not None and value >= 0.6 else "#172642")
        figure.colorbar(image, ax=ax, fraction=0.046, label="Fraction")
        markdown.extend(["", f"## {title}", "", f"| Surrogate | {' | '.join(names)} |",
                         f"| --- | {' | '.join(['---:'] * len(names))} |"])
        for source, row in zip(names, values):
            markdown.append(f"| {source} | {' | '.join(map(_percent, row))} |")
    figure.savefig(directory / "transfer_heatmap.png", dpi=300)
    (directory / "transfer_matrix.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8", newline="\n",
    )


def main() -> None:
    """Read a transfer manifest and write counts, tables and a heatmap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(args.device)
    used = {}
    models = {}
    for name, spec in config["models"].items():
        if not name.strip() or any(item in name for item in ("|", "\n", "\r")):
            raise ValueError("Model labels must be nonempty and fit on one Markdown table cell")
        path = (args.checkpoint_root / spec["checkpoint"]).resolve()
        state = load_checkpoint(path)
        model = build_model(**spec["model"]).to(device)
        model.load_state_dict(state["model_state_dict"])
        models[name] = model
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        used[name] = {
            "path": str(path), "sha256": digest.hexdigest(), "seed": state["metadata"]["seed"],
            "training_commit": state["metadata"]["git_commit"],
        }
    attack = config.get("attack", {})
    norm = attack.get("norm", "Linf")
    eps = float(attack.get("eps", 8 / 255 if norm == "Linf" else 0.5))
    effective = {**config, "paths": {"data_dir": str(args.data_dir.resolve())}, "seed": args.seed}
    metadata = experiment_metadata(effective, args.seed, device)
    report = evaluate_transfer_matrix(
        models, _load_test(effective), build_attack, device=device, eps=eps, norm=norm,
        max_samples=args.max_samples, seed=args.seed,
    )
    _write_artifacts(args.output_dir, report, {
        "git_commit": metadata["git_commit"], "metadata": metadata, "checkpoints": used,
        "attack": {"name": "pgd", "norm": norm, "eps": eps,
                   "alpha": 2 / 255 if norm == "Linf" else 0.1,
                   "steps": 20, "random_start": True, "restarts": 1},
        "batch_size": config["data"]["batch_size"],
    })


if __name__ == "__main__":
    main()
