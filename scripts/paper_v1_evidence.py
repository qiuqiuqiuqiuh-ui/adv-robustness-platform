"""Verify the accepted CIFAR-10 reports and export the v1 diagnostic tables."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

ARCHIVE = Path("outputs/stage-b-results")
AA_REVISION = "a39220048b3c9f2cca9a4d3a54604793c68eca7e"


@dataclass(frozen=True)
class Entry:
    model: str
    group: str
    method: str
    norm: str
    report: Path
    weight: Path


def entries(root: Path) -> list[Entry]:
    base = root / ARCHIVE
    methods = ("erm", "pgd_at", "trades")
    ids = {name: f"stageb-linf-base-{name}-s42" for name in methods}
    k1 = []
    for index, name in enumerate(methods, start=1):
        checkpoint = "best_clean.pt" if name == "erm" else "best_robust.pt"
        weight = base / "k1" / f"{name.replace('_', '-')}-e100/checkpoints" / ids[name] / checkpoint
        k1.append(Entry(f"M{index}", "K1", name, "Linf",
                        base / "reports" / ids[name] / "eval_report.json", weight))
    k3 = []
    for model, name in zip(("M1", "M4", "M5"), methods):
        weight = k1[0].weight if name == "erm" else (
            base / "k3" / f"{name.replace('_', '-')}-l2-formal-colab-a100/checkpoints"
            / f"stageb-l2-base-{name}-s42/best_robust.pt"
        )
        k3.append(Entry(model, "K3", name, "L2", base / "k3/l2-three-way-10k-colab"
                        / name / "reports/eval_report.json", weight))
    colab = []
    for model, name in (("M6", "pgd_at"), ("M7", "trades")):
        folder = base / "k2/colab-seed42-defenses" / name
        receipt = read_json(folder / "evaluation-complete.json")
        evaluation = Path(str(receipt["evaluation_directory"]).replace("\\", "/")).name
        weight = folder / "best-weights" / f"{receipt['best_sha256']}.pt"
        colab.append(Entry(model, "Colab", name, "Linf",
                           folder / evaluation / "reports/eval_report.json", weight))
    return k1 + k3 + colab


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def verified_reports(root: Path):
    """Cross-check report bytes against the existing acceptance evidence and weight SHA."""
    base = root / ARCHIVE
    k1 = read_json(base / "k1/seed42-comparison-audit.json")["results"]
    fixed = {}
    for filename in (
        "k3/l2-three-way-10k-colab/review-evidence-2026-12-03.json",
        "k2/colab-seed42-defenses/review-evidence-2026-12-04.json",
    ):
        fixed.update({item["path"]: item["sha256"] for item in read_json(base / filename)["files"]})
    for entry in entries(root):
        report = read_json(entry.report)
        report_hash = sha256(entry.report)
        expected = (k1[entry.method]["report_sha256"] if entry.group == "K1"
                    else fixed[entry.report.relative_to(root).as_posix()])
        provenance = report["provenance"]
        weight_hash = sha256(entry.weight)
        evaluation = report["metadata"]["config"]["evaluation"]
        identity = (report["num_samples"], provenance["training_seed"], provenance["split"],
                    provenance["dataset"], provenance["autoattack_revision"])
        if (
            report_hash != expected or weight_hash != provenance["checkpoint_sha256"]
            or identity != (10000, 42, "test", "cifar10", AA_REVISION)
            or evaluation.get("norm", "Linf") != entry.norm or evaluation.get("ece_bins", 15) != 15
            or report["metadata"]["config"]["training"]["method"] != entry.method
        ):
            raise ValueError(f"Unexpected source identity or protocol for {entry.report}")
        if any(value["status"] != "PASS" for value in report["sanity_checks"].values()):
            raise ValueError(f"Unpassed diagnostic in {entry.report}")
        yield entry, report, report_hash, weight_hash


def metrics_fields(metrics: dict) -> dict:
    accuracy = float(metrics["accuracy"])
    confidence = float(metrics["confidence"])
    ece = float(metrics["ece"])
    gap = confidence - accuracy
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (accuracy, confidence, ece)):
        raise ValueError("Expected finite top-label probabilities and accuracy")
    if abs(gap) > ece + 1e-6:
        raise ValueError("Absolute signed gap exceeds ECE")
    return {"accuracy": accuracy, "confidence": confidence, "gap": gap, "ece": ece,
            "nll": float(metrics["loss"])}


def export(root: Path, output: Path) -> None:
    diagnostic, sweeps, provenance_rows = [], [], []
    for entry, report, report_hash, weight_hash in verified_reports(root):
        identity = dict(model=entry.model, group=entry.group, method=entry.method, norm=entry.norm)
        probes = report["probe_metrics"]
        clean = metrics_fields(report["clean_metrics"])
        aa = metrics_fields(probes["autoattack"])
        lower = min(-clean["gap"], aa["gap"]) if clean["gap"] < 0 < aa["gap"] else None
        for domain in ("clean", "fgsm" if entry.norm == "Linf" else "fgm_l2", "pgd20", "autoattack"):
            metrics = clean if domain == "clean" else metrics_fields(probes[domain])
            diagnostic.append({**identity, "domain": domain, "n": report["num_samples"], **metrics,
                               "scalar_lower_bound_clean_aa": lower})
        native_epsilon = report["metadata"]["config"]["evaluation"]["eps"]
        for point in report["epsilon_curves"]["pgd20"]:
            epsilon = point["epsilon"]
            probe = "pgd20" if epsilon == native_epsilon else f"sweep_{epsilon:.17g}"
            sweeps.append({**identity, "epsilon": epsilon, **metrics_fields(probes[probe])})
        provenance_rows.append({
            **identity, "report": entry.report.relative_to(root).as_posix(), "report_sha256": report_hash,
            "checkpoint": entry.weight.relative_to(root).as_posix(), "checkpoint_sha256": weight_hash,
            "training_commit": report["provenance"]["training_commit"],
            "evaluation_commit": report["provenance"]["evaluation_commit"],
            "reported_training_gpu": report["provenance"]["training_gpu_name"],
            "reported_evaluation_gpu": report["metadata"]["gpu_name"],
        })
    write_csv(output / "stage_b_calibration.csv", diagnostic)
    write_csv(output / "stage_b_epsilon.csv", sweeps)
    write_csv(output / "report_provenance.csv", provenance_rows)
    print(f"Verified {len(provenance_rows)} reports, {len(diagnostic)} probe rows, {len(sweeps)} sweep rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.root.resolve(), args.output.resolve())
