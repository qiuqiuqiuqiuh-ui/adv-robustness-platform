import hashlib
import json
import sys

import pytest

from scripts.track_calibration import COHORTS, MANIFESTS, audit_archives, build_rows, main

REPORT = "reports/test-k1/eval_report.json"
CHECKPOINT = "checkpoints/test-k1/best_clean.pt"


@pytest.fixture
def accepted_archive(tmp_path):
    bundle = tmp_path / "k1" / "test-k1"
    checkpoint = bundle / CHECKPOINT
    payload = b"checkpoint bytes for checksum testing"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    commit = "8" * 40
    metrics = {"accuracy": 0.5, "confidence": 0.7, "ece": 0.3, "robust_accuracy": 0.1}
    report = {
        "checkpoint": "/kaggle/working/" + CHECKPOINT,
        "num_samples": 4,
        "provenance": {
            "dataset": "cifar10", "split": "test", "training_seed": 42,
            "checkpoint_sha256": digest, "evaluation_commit": commit, "training_commit": commit,
        },
        "metadata": {"config": {"evaluation": {"eps": 8 / 255}, "training": {"method": "erm"}}},
        "clean_metrics": metrics,
        "probe_metrics": dict.fromkeys(("fgsm", "pgd20", "autoattack"), metrics),
    }
    data = json.dumps(report).encode()
    for path in (tmp_path / REPORT, bundle / REPORT):
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    manifest = {
        "git_commit": commit,
        "files": {REPORT: hashlib.sha256(data).hexdigest(), CHECKPOINT: digest},
    }
    (bundle / "manifests").mkdir()
    (bundle / "manifests" / "output.json").write_text(json.dumps(manifest), encoding="utf-8")
    receipt = {"kaggle_version": "owner/test-eval/3", "best_checkpoint_sha256": digest}
    bundle.with_name("test-k1-audit.json").write_text(json.dumps(receipt), encoding="utf-8")
    for name, cohort in zip(MANIFESTS, COHORTS):
        seeds = (42, 43) if cohort == "multiseed" else (42,)
        row = [
            {
                "report": REPORT if cohort == "multiseed" and seed == 42
                else f"reports/{cohort}-{seed}/eval_report.json",
                "method": "erm", "seed": seed,
            }
            for seed in seeds
        ]
        plan = {"schema_version": 1, "kind": cohort, "runs": row}
        (tmp_path / name).write_text(json.dumps(plan), encoding="utf-8")
    return tmp_path


def test_tracker_uses_same_domain_accuracy_and_never_imputes_future_results(accepted_archive):
    rows = build_rows(accepted_archive, expected_samples=4)
    probes = [row for row in rows if row["status"] == "observed"]
    assert [row["probe"] for row in probes] == ["clean", "fgsm", "pgd20", "autoattack"]
    for row in probes:
        assert row["accuracy"] == 0.5
        assert row["signed_gap"] == pytest.approx(0.2)
        assert row["ece"] == 0.3
    pending = [row for row in rows if row["status"] == "pending"]
    assert {row["batch"] for row in pending} == {"K2", "EMA", "beta", "L2"}
    assert all("signed_gap" not in row and "ece" not in row for row in pending)


def test_archive_audit_detects_byte_changes_and_supports_fixed_versions(accepted_archive):
    good, *pending = audit_archives(accepted_archive)
    assert good["status"] == "verified_local"
    assert all(row["status"] == "pending_report" for row in pending)
    path = accepted_archive / good["checkpoint"]
    content = path.read_bytes()
    path.write_bytes(b"wrong checkpoint")
    assert audit_archives(accepted_archive)[0]["status"] == "incomplete_archive"
    path.unlink()
    fixed = audit_archives(accepted_archive)[0]
    assert fixed["status"] == "fixed_version_recorded"
    assert fixed["fixed_kaggle_version"] == "owner/test-eval/3"
    assert fixed["checkpoint"] == CHECKPOINT
    path.write_bytes(content)
    canonical = accepted_archive / REPORT
    original = accepted_archive / good["original_report"]
    source_data = canonical.read_bytes()
    canonical.write_bytes(source_data + b"\n")
    assert audit_archives(accepted_archive)[0]["status"] == "incomplete_archive"
    canonical.write_bytes(source_data)
    original.write_bytes(source_data + b"\n")
    assert audit_archives(accepted_archive)[0]["status"] == "incomplete_archive"


def test_strict_cli_passes_when_all_batch_types_are_verified(accepted_archive, monkeypatch):
    base = json.loads((accepted_archive / REPORT).read_text(encoding="utf-8"))
    stage = accepted_archive
    for manifest_name, cohort in zip(MANIFESTS, COHORTS):
        path = stage / manifest_name
        plan = json.loads(path.read_text(encoding="utf-8"))
        for run in plan["runs"]:
            rel_report = run["report"]
            if rel_report == REPORT:
                continue
            if cohort == "trades_beta":
                run.update(method="trades", beta=3.0)
            if cohort == "ema":
                run.update(method="pgd_at", ema=True)
            provenance = {**base["provenance"], "training_seed": run["seed"]}
            train = {name: run[name] for name in ("method", "beta") if name in run}
            config = {"training": train, "evaluation": {"eps": 8 / 255}}
            probes = dict(base["probe_metrics"])
            if cohort == "l2":
                config["evaluation"].update(norm="L2", eps=0.5)
                probes["fgm_l2"] = probes.pop("fgsm")
            if "ema" in run:
                provenance["ema_weights_exported"] = run["ema"]
            report = {**base, "provenance": provenance,
                      "metadata": {"config": config}, "probe_metrics": probes}
            payload = json.dumps(report).encode()
            bundle = stage / "accepted" / cohort
            for archive_path in (stage / rel_report, bundle / rel_report):
                archive_path.parent.mkdir(parents=True)
                archive_path.write_bytes(payload)
            (bundle / CHECKPOINT).parent.mkdir(parents=True)
            reference = stage / "k1" / "test-k1" / CHECKPOINT
            (bundle / CHECKPOINT).write_bytes(reference.read_bytes())
            files = {rel_report: hashlib.sha256(payload).hexdigest(),
                     CHECKPOINT: provenance["checkpoint_sha256"]}
            (bundle / "manifests").mkdir()
            (bundle / "manifests" / "output.json").write_text(
                json.dumps({"git_commit": provenance["evaluation_commit"], "files": files}),
                encoding="utf-8",
            )
        path.write_text(json.dumps(plan), encoding="utf-8")

    output = stage.parent / (stage.name + "-result")
    monkeypatch.setattr(sys, "argv", [
        "track_calibration.py", "--archive", str(stage), "--csv", str(output / "metrics.csv"),
        "--archive-csv", str(output / "archive.csv"), "--expected-samples", "4",
        "--require-complete",
    ])
    main()
    assert "pending" not in (output / "archive.csv").read_text(encoding="utf-8")
    for batch in ("K1", "K2", "EMA", "beta", "L2"):
        assert f",{batch}," in (output / "metrics.csv").read_text(encoding="utf-8")
