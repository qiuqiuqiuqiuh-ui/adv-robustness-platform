"""Track calibration from archived Stage B reports without running models."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

MANIFESTS = (
    "linf_multiseed.yaml", "ema_ablation.yaml", "trades_beta_pareto.yaml", "l2_benchmark.yaml",
)
COHORTS = ("multiseed", "ema", "trades_beta", "l2")
COLUMNS = (
    "cohort", "batch", "method", "seed", "beta", "ema", "report", "status",
    "norm", "epsilon", "num_samples", "ece_bins", "probe", "accuracy",
    "confidence", "signed_gap", "ece",
)
ARCHIVE_COLUMNS = (
    "report", "batches", "status", "report_sha256", "original_report", "checkpoint",
    "checkpoint_sha256", "artifact_manifest", "fixed_kaggle_version", "training_commit",
    "evaluation_commit", "detail",
)


def _relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"Expected an archive-relative POSIX path: {value!r}")
    return path


def _planned_runs(archive: Path) -> list[dict[str, Any]]:
    rows = []
    for name, expected in zip(MANIFESTS, COHORTS):
        manifest = yaml.safe_load((archive / name).read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1 or manifest["kind"] != expected:
            raise ValueError(f"Unsupported manifest in {name}")
        for run in manifest["runs"]:
            path = _relative_path(run["report"])
            if len(path.parts) != 3 or path.parts[0] != "reports" or path.name != "eval_report.json":
                raise ValueError(f"Unexpected canonical report path in {name}: {path}")
            batch = "K1" if run["seed"] == 42 else "K2"
            if expected != "multiseed":
                batch = {"ema": "EMA", "trades_beta": "beta", "l2": "L2"}[expected]
            rows.append({**run, "cohort": expected, "batch": batch})
    return rows


def _probability(metrics: dict, key: str) -> float:
    value = metrics[key]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid probability for {key}")
    return float(value)


def build_rows(archive: Path, expected_samples: int = 10000) -> list[dict[str, Any]]:
    """Use probe accuracy over the same examples as confidence and ECE."""
    if expected_samples < 1:
        raise ValueError("expected_samples must be positive")
    rows = []
    for run in _planned_runs(archive):
        path = archive / run["report"]
        if not path.is_file():
            rows.append({**run, "status": "pending"})
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            provenance = report["provenance"]
            config = report["metadata"]["config"]
            evaluation = config["evaluation"]
            if (
                (provenance["dataset"], provenance["split"]) != ("cifar10", "test")
                or report["num_samples"] != expected_samples
                or provenance["training_seed"] != run["seed"]
                or config["training"]["method"] != run["method"]
                or ("beta" in run and config["training"]["beta"] != run["beta"])
                or ("ema" in run and provenance.get("ema_weights_exported", False) != run["ema"])
            ):
                raise ValueError("Report identity does not match the Stage B manifest")
            expected_norm = "L2" if run["cohort"] == "l2" else "Linf"
            norm = evaluation.get("norm", "Linf")
            epsilon = _probability(evaluation, "eps")
            expected_epsilon = 0.5 if expected_norm == "L2" else 8 / 255
            bins = evaluation.get("ece_bins", 15)
            if norm != expected_norm or epsilon != expected_epsilon or type(bins) is not int or bins < 1:
                raise ValueError("Evaluation norm, budget, or ECE bins disagree with the protocol")
            single_step = "fgm_l2" if norm == "L2" else "fgsm"
            for probe in ("clean", single_step, "pgd20", "autoattack"):
                metrics = report["clean_metrics"] if probe == "clean" else report["probe_metrics"][probe]
                accuracy = _probability(metrics, "accuracy")
                confidence = _probability(metrics, "confidence")
                ece = _probability(metrics, "ece")
                gap = confidence - accuracy
                if abs(gap) > ece + 1e-6:
                    raise ValueError(f"{probe}: absolute signed gap exceeds ECE")
                rows.append({
                    **run, "status": "observed", "norm": norm,
                    "epsilon": 0.0 if probe == "clean" else epsilon,
                    "num_samples": expected_samples, "ece_bins": bins,
                    "probe": probe, "accuracy": accuracy,
                    "confidence": confidence, "signed_gap": gap, "ece": ece,
                })
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _accepted_copy(
    archive: Path, report: str, report_sha: str, provenance: dict[str, Any],
    best_name: str, bundles: list[tuple[Path, dict[str, Any]]],
) -> dict[str, str]:
    checkpoint_sha = provenance["checkpoint_sha256"]
    fixed_source = None
    for manifest_path, bundle in bundles:
        files = bundle["files"]
        if files.get(report) != report_sha or bundle["git_commit"] != provenance["evaluation_commit"]:
            continue
        root = manifest_path.parent.parent
        original = root / report
        if not original.is_file() or _sha256(original) != report_sha:
            continue
        receipt = root.with_name(root.name + "-audit.json")
        receipt_data = json.loads(receipt.read_text(encoding="utf-8-sig")) if receipt.is_file() else {}
        version = receipt_data.get("kaggle_version", "")
        if not re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", version):
            version = ""
        for key, expected in files.items():
            if expected != checkpoint_sha or not key.startswith("checkpoints/"):
                continue
            checkpoint_path = _relative_path(key)
            if checkpoint_path.name != best_name:
                continue
            checkpoint = root / checkpoint_path
            record = {
                "original_report": original.relative_to(archive).as_posix(),
                "checkpoint": checkpoint.relative_to(archive).as_posix(),
                "artifact_manifest": manifest_path.relative_to(archive).as_posix(),
                "fixed_kaggle_version": version,
            }
            if checkpoint.is_file():
                if _sha256(checkpoint) == checkpoint_sha:
                    return {**record, "status": "verified_local"}
            elif version and receipt_data.get("best_checkpoint_sha256") == checkpoint_sha:
                fixed_source = {**record, "checkpoint": key, "status": "fixed_version_recorded",
                                "detail": "Remote checkpoint bytes were not read"}
    return fixed_source or {
        "status": "incomplete_archive",
        "detail": "No matching original report and best checkpoint in notebook manifest",
    }


def audit_archives(archive: Path) -> list[dict[str, str]]:
    """Verify accepted copies with the original notebook manifest, using only local files."""
    expected = defaultdict(list)
    for run in _planned_runs(archive):
        expected[run["report"]].append(run["batch"])
    bundles = []
    for path in sorted(archive.rglob("manifests/*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        if expected.keys() & manifest.get("files", {}).keys():
            bundles.append((path, manifest))
    rows = []
    for report, batches in expected.items():
        record = {"report": report, "batches": ",".join(dict.fromkeys(batches))}
        canonical = archive / report
        if not canonical.is_file():
            rows.append({**record, "status": "pending_report"})
            continue
        data = canonical.read_bytes()
        report_sha = hashlib.sha256(data).hexdigest()
        document = json.loads(data)
        provenance = document["provenance"]
        best_name = PurePosixPath(document["checkpoint"].replace("\\", "/")).name
        digest = provenance["checkpoint_sha256"]
        if best_name not in ("best_clean.pt", "best_robust.pt") or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{canonical}: expected best checkpoint and SHA-256")
        rows.append({
            **record, "report_sha256": report_sha, "checkpoint_sha256": digest,
            "training_commit": provenance["training_commit"],
            "evaluation_commit": provenance["evaluation_commit"],
            **_accepted_copy(archive, report, report_sha, provenance, best_name, bundles),
        })
    return rows


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--archive-csv", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--expected-samples", type=int, default=10000)
    args = parser.parse_args()
    try:
        archive = args.archive.resolve()
        if args.archive_csv and args.archive_csv.resolve() == args.csv.resolve():
            raise ValueError("Metrics CSV and archive CSV need different paths")
        if any(path.resolve().is_relative_to(archive) for path in (args.csv, args.archive_csv) if path):
            raise ValueError("Output CSVs must be outside the read-only Stage B archive")
        audits = audit_archives(archive)
        if args.archive_csv:
            _write_csv(args.archive_csv, ARCHIVE_COLUMNS, audits)
        if any(row["status"] == "incomplete_archive" for row in audits):
            failed = [row["report"] for row in audits if row["status"] == "incomplete_archive"]
            raise ValueError(f"Archive integrity failed: {', '.join(failed)}")
        rows = build_rows(archive, args.expected_samples)
        observed_reports = {row["report"] for row in rows if row["status"] == "observed"}
        if observed_reports != {row["report"] for row in audits if row["status"] != "pending_report"}:
            raise ValueError("Available reports changed during the audit, retry with the accepted archive")
        _write_csv(args.csv, COLUMNS, rows)
        if args.require_complete and any(row["status"] == "pending_report" for row in audits):
            missing = sum(row["status"] == "pending_report" for row in audits)
            raise ValueError(f"{missing} distinct Stage B reports are still pending")
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    pending = sum(row["status"] == "pending" for row in rows)
    print(f"{len(observed_reports)} distinct reports, {pending} pending cohort entries -> {args.csv}")


if __name__ == "__main__":
    main()
