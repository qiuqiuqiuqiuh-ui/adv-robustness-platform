import csv
import hashlib
import json
import runpy
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from matplotlib.figure import Figure
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adv_platform.attacks import build_attack
from adv_platform.evaluation import pipeline
from adv_platform.evaluation.plotting import plot_robustness_curves
from adv_platform.evaluation.stage_b_reports import read_cohort
from adv_platform.utils.checkpoint import save_checkpoint
from adv_platform.utils.seed import capture_rng_state


def test_formal_l2_pipeline(tmp_path, monkeypatch):
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    pixels = torch.linspace(0, 1, 16).reshape(4, 1, 2, 2)
    labels = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(pixels, labels), batch_size=3)
    monkeypatch.setattr(pipeline, "build_model", lambda **_: model)
    monkeypatch.setattr(pipeline, "_load_test", lambda _: loader)
    checkpoint = tmp_path / "best_robust.pt"
    save_checkpoint(checkpoint, {
        "epoch": 0, "model_state_dict": model.state_dict(), "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": 0.5, "rng_state": capture_rng_state(),
        "metadata": {"seed": 42, "git_commit": None, "config": {}, "gpu_name": None, "timestamp": ""},
    })
    seen = []

    def attack_factory(spec):
        seen.append(spec.copy())
        if spec["name"] == "autoattack":
            # Optional upstream dependency is intentionally absent in the CPU CI environment.
            return build_attack({"name": "pgd", "norm": spec["norm"], "eps": spec["eps"],
                                 "alpha": 0.1, "steps": 2})
        return build_attack(spec)

    config = {
        "seed": 42, "device": "cpu", "resume": None, "model": {"num_classes": 2},
        "training": {"method": "trades"},
        "paths": {"checkpoint_dir": str(tmp_path), "report_dir": str(tmp_path),
                  "log_dir": str(tmp_path)},
        "evaluation": {"norm": "L2", "autoattack": True},
    }
    report = json.loads(pipeline.run_evaluation(config, attack_factory=attack_factory).read_text())
    assert report["num_samples"] == 4
    assert set(report["robust_acc"]) == {"fgm_l2", "pgd20", "autoattack"}
    assert report["sanity_checks"]["perturbation_bounds"]["status"] == "PASS"
    assert "FGM-L2" in report["sanity_checks"]["iterative_vs_single_step"]["detail"]
    assert [point["epsilon"] for point in report["epsilon_curves"]["pgd20"]] == [
        0.0, 0.25, 0.5, 0.75, 1.0, 1.5,
    ]
    assert all(spec["norm"] == "L2" for spec in seen)
    assert seen[0]["steps"] == 1 and not seen[0]["random_start"] and seen[0]["alpha"] == 0.5
    assert next(spec for spec in seen if spec["name"] == "autoattack")["eps"] == 0.5
    with Image.open(tmp_path / "robustness_curves.png") as chart:
        assert chart.info["dpi"][0] == pytest.approx(300, abs=0.01)


def test_l2_zero_budget_and_plot_units(monkeypatch, tmp_path):
    probes, _, _ = pipeline._build_probes(
        {"norm": "L2", "eps": 0, "epsilon_sweep": [0], "large_eps": None}, build_attack, 42,
    )
    assert probes["fgm_l2"].norm == "L2" and probes["fgm_l2"].eps == 0
    with pytest.raises(ValueError, match="Linf or L2"):
        pipeline._build_probes({"norm": "L1"}, build_attack, 42)

    def check_plot(fig, *args, **kwargs):
        assert list(fig.axes[0].lines[0].get_xdata()) == [0, 0.5]
        assert fig.axes[0].get_xlabel() == "Pixel-space L2 epsilon"

    monkeypatch.setattr(Figure, "savefig", check_plot)
    plot_robustness_curves(tmp_path / "l2.png", {"PGD-20": [
        {"epsilon": 0, "robust_acc": 1}, {"epsilon": 0.5, "robust_acc": 0.4},
    ]}, norm="L2")

def test_provenance_and_external_cli(tmp_path, monkeypatch):
    from adv_platform.models.robustbench_adapter import ROBUSTBENCH_REVISION

    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    loader = DataLoader(TensorDataset(torch.rand(4, 1, 2, 2), torch.tensor([0, 1, 0, 1])), batch_size=3)
    monkeypatch.setattr(pipeline, "_load_test", lambda _: loader)
    monkeypatch.setattr(pipeline, "build_model", lambda **_: model)
    config = {
        "seed": 42, "device": "cpu", "resume": None, "model": {"num_classes": 2},
        "training": {"method": "erm", "epochs": 100},
        "paths": {"checkpoint_dir": str(tmp_path), "report_dir": str(tmp_path),
                  "log_dir": str(tmp_path)},
        "evaluation": {"record_provenance": True, "epsilon_sweep": [0]},
    }
    checkpoint = tmp_path / "best_clean.pt"
    save_checkpoint(checkpoint, {
        "epoch": 99, "model_state_dict": model.state_dict(), "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": None, "rng_state": capture_rng_state(),
        "metadata": {"seed": 42, "git_commit": "a" * 40, "config": config, "git_dirty": False,
                     "gpu_name": None, "timestamp": ""},
    })
    actual = json.loads(pipeline.run_evaluation(config).read_text(encoding="utf-8"))
    identity = actual["provenance"]
    assert identity["training_commit"] == "a" * 40
    assert identity["evaluation_commit"] == actual["metadata"]["git_commit"]
    assert identity["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert identity["training_config"]["training"]["epochs"] == 100
    config["evaluation"].pop("record_provenance")
    assert "provenance" not in json.loads(pipeline.run_evaluation(config).read_text())

    monkeypatch.setattr(pipeline, "_installed_revision", lambda _: ROBUSTBENCH_REVISION)
    received = []

    def load_external(model_id, **options):
        received.append((model_id, options))
        return model

    monkeypatch.setattr(pipeline, "load_robustbench_model", load_external)
    external = {
        "model": {"source": "robustbench", "id": "fixture", "dataset": "cifar10", "threat_model": "L2"},
        "data": {"batch_size": 3}, "evaluation": {"norm": "L2", "epsilon_sweep": [0]},
    }
    source = tmp_path / "external.yaml"
    source.write_text(yaml.safe_dump(external), encoding="utf-8")
    output = tmp_path / "external report"
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_external.py"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--config", str(source), "--device", "cpu", "--report-dir", str(output),
        "--log-dir", str(output), "--max-samples", "3",
    ])
    runpy.run_path(str(script), run_name="__main__")
    report = json.loads((output / "eval_report.json").read_text(encoding="utf-8"))
    assert report["num_samples"] == 3 and report["checkpoint"] == "robustbench:fixture"
    assert report["provenance"]["training_commit"] is None
    assert report["provenance"]["upstream_revision"] == ROBUSTBENCH_REVISION
    assert received == [("fixture", {"dataset": "cifar10", "threat_model": "L2"})]

    model_dir = tmp_path / "model cache"
    weights = model_dir / "cifar10" / "Linf" / "Carmon2019Unlabeled.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"upstream weight fixture")
    external["model"].update(id="Carmon2019Unlabeled", threat_model="Linf", model_dir=str(model_dir))
    external["evaluation"]["norm"] = "Linf"
    source.write_text(yaml.safe_dump(external), encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    report = json.loads((output / "eval_report.json").read_text(encoding="utf-8"))
    assert report["provenance"]["checkpoint_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert report["provenance"]["training_commit"] is None

    monkeypatch.chdir(model_dir)
    external["model"]["model_dir"] = ""
    source.write_text(yaml.safe_dump(external), encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    report = json.loads((output / "eval_report.json").read_text(encoding="utf-8"))
    assert report["provenance"]["checkpoint_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()

    external["evaluation"]["norm"] = "L2"
    with pytest.raises(ValueError, match="match evaluation.norm"):
        pipeline.run_external_evaluation(external)


def _cohort_manifest(tmp_path, pareto=False):
    metric_pairs = [(0.81, 0.46), (0.82, 0.47), (0.82, 0.47), (0.79, 0.49)]
    if pareto:
        manifest = {"schema_version": 1, "kind": "trades_beta", "required_seed": 42,
                    "required_betas": [1.0, 3.0, 6.0, 10.0]}
        keys = [("trades", 42, beta) for beta in manifest["required_betas"]]
    else:
        manifest = {"schema_version": 1, "kind": "multiseed",
                    "required_methods": ["erm", "pgd_at", "trades"], "required_seeds": [44, 42, 43]}
        keys = [(method, seed, None) for method in manifest["required_methods"] for seed in (42, 43, 44)]
    rows = []
    for index, (method, seed, beta) in enumerate(keys):
        clean, aa = metric_pairs[index] if pareto else (0.9, 0.3 + 0.01 * index)
        data = {"batch_size": 128, "val_size": 5000}
        training = {"method": method, "epochs": 100}
        if beta is not None:
            training["beta"] = beta
        model = {"name": "resnet18_cifar", "normalized": True, "num_classes": 10}
        config = {"data": data, "model": model, "training": training,
                  "evaluation": {"autoattack": True}, "seed": seed, "optimizer": {"name": "sgd"}}
        training_config = deepcopy(config)
        training_config["training"]["stop_after_epoch"] = 100
        report = {
            "num_samples": 10000, "clean_acc": clean,
            "robust_acc": {"fgsm": 0.57, "pgd20": 0.52, "autoattack": aa},
            "epsilon_curves": {"pgd20": [
                {"epsilon": 0, "robust_acc": clean}, {"epsilon": 8 / 255, "robust_acc": 0.52},
            ]},
            "sanity_checks": {"perturbation_bounds": {"status": "PASS"},
                              "epsilon_monotonicity": {"status": "WARN"}},
            "metadata": {"git_commit": "e" * 40, "git_dirty": False, "seed": seed, "config": config,
                         "gpu_name": "T4", "torch_version": "2.6", "cuda_version": "12"},
            "provenance": {
                "schema_version": 1, "dataset": "cifar10", "split": "test", "weights_source": "local",
                "evaluation_commit": "e" * 40, "training_commit": "a" * 40,
                "checkpoint_sha256": f"{index:064x}", "training_git_dirty": False,
                "training_config": training_config, "training_seed": seed,
                "training_gpu_name": "T4", "training_torch_version": "2.6",
                "training_cuda_version": "12", "torchvision_version": "0.21",
                "autoattack_revision": "b" * 40,
            },
        }
        path = tmp_path / f"report-{index}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        row = {"method": method, "seed": seed, "report": path.name}
        if beta is not None:
            row["beta"] = beta
        rows.append(row)
    manifest["runs"] = rows
    path = tmp_path / "manifest.yml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return path, manifest


def _aggregate_cli(module, manifest, output, monkeypatch, *flags):
    script = Path(__file__).resolve().parents[1] / "scripts" / f"{module}.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--manifest", str(manifest),
                                    "--output-dir", str(output), *flags])
    runpy.run_path(str(script), run_name="__main__")


def test_multiseed_cli_writes_matched_pairs(tmp_path, monkeypatch):
    manifest, _ = _cohort_manifest(tmp_path)
    output = tmp_path / "matched outputs"
    _aggregate_cli("aggregate_multiseed", manifest, output, monkeypatch)
    csv_path = output / "multiseed_table.csv"
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    entry = next(x for x in rows if x["estimate"] == "paired_summary" and x["metric"] == "autoattack"
                 and x["method"] == "trades" and x["reference"] == "pgd_at")
    assert entry["n"] == "3" and float(entry["mean"]) == pytest.approx(0.03)
    erm = next(x for x in rows if x["estimate"] == "summary" and x["method"] == "erm"
               and x["metric"] == "autoattack")
    assert float(erm["mean"]) == pytest.approx(0.31) and float(erm["std"]) == pytest.approx(0.01)
    assert b"\r" not in csv_path.read_bytes()
    markdown = (output / "multiseed_table.md").read_bytes()
    assert b"\r" not in markdown and b"Diagnostics" in markdown
    assert (output / "multiseed_robustness_curves.png").is_file()


@pytest.mark.parametrize(("mutation", "error"), [
    ("mixed", "ineligible"), ("hidden_mixed", "Inconsistent training runtime"),
    ("gap", "Inconsistent training runtime"), ("short", "does not cover all"),
    ("report_hash", "does not match the report"), ("missing", "receipt is required"),
    (None, None),
])
def test_strict_cohort_checks_receipts_and_continuous_training_lineage(tmp_path, mutation, error):
    path, manifest = _cohort_manifest(tmp_path)
    manifest["require_runtime_lineage"] = True
    runtime = {"gpu_name": "T4", "torch": "2.6", "torchvision": "0.21", "cuda": "12", "device": "cuda:0"}
    for index, row in enumerate(manifest["runs"]):
        target = tmp_path / row["report"]
        report = json.loads(target.read_text(encoding="utf-8"))
        report["sanity_checks"]["epsilon_monotonicity"]["status"] = "PASS"
        report_bytes = json.dumps(report).encode()
        target.write_bytes(report_bytes)
        receipt = {
            "identity": {"method": row["method"], "seed": row["seed"], "git_commit": "a" * 40, "runtime": runtime},
            "num_samples": 10000, "best_sha256": report["provenance"]["checkpoint_sha256"],
            "ready_for_acceptance": True, "mixed_training_hardware": False,
            "formal_same_environment_eligible": True, "evaluation_runtime": runtime,
            "runtime_segments": [{"first_epoch": 1, "last_epoch": 100, "runtime": runtime}],
            "files": {"reports/eval_report.json": hashlib.sha256(report_bytes).hexdigest()},
        }
        if index == 0:
            if mutation == "missing":
                continue
            if mutation == "mixed":
                receipt["mixed_training_hardware"] = True
            if mutation == "hidden_mixed":
                receipt["runtime_segments"] = [
                    {"first_epoch": 1, "last_epoch": 30, "runtime": {**runtime, "gpu_name": "A100"}},
                    {"first_epoch": 31, "last_epoch": 100, "runtime": runtime},
                ]
            if mutation == "gap":
                receipt["runtime_segments"][0]["first_epoch"] = 2
            if mutation == "short":
                receipt["runtime_segments"][0]["last_epoch"] = 99
            if mutation == "report_hash":
                target.write_bytes(report_bytes + b"\n")
            # Original Colab archive layout is recognized without a separate manifest path.
            bundle = tmp_path / "experiment"
            destination = bundle / "evaluation-id" / "reports" / "eval_report.json"
            destination.parent.mkdir(parents=True)
            target.rename(destination)
            row["report"] = destination.relative_to(tmp_path).as_posix()
            receipt_path = bundle / "evaluation-complete.json"
        else:
            receipt_path = tmp_path / f"receipt-{index}.json"
            row["completion_receipt"] = receipt_path.name
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    if error:
        with pytest.raises(ValueError, match=error):
            read_cohort(path, "multiseed", 10000)
    else:
        assert len(read_cohort(path, "multiseed", 10000).observations) == 9


@pytest.mark.parametrize(("mutation", "problem"), [
    ("duplicate", "duplicate"), ("missing", "Missing"), ("sha", "training_commit"),
    ("gpu", "training_gpu"), ("bounds", "bounds"), ("size", "10000"), ("protocol", "Mixed"),
    ("settings", "settings differ"), ("old", "provenance"),
])
def test_cohort_rejects_mixed_or_missing_evidence(tmp_path, mutation, problem):
    path, manifest = _cohort_manifest(tmp_path)
    if mutation == "duplicate":
        manifest["runs"].append(manifest["runs"][0])
    elif mutation == "missing":
        manifest["runs"].pop()
    else:
        target = tmp_path / "report-1.json"
        report = json.loads(target.read_text(encoding="utf-8"))
        if mutation == "sha":
            report["provenance"]["training_commit"] = "c" * 40
        elif mutation == "gpu":
            report["provenance"]["training_gpu_name"] = "A100"
        elif mutation == "bounds":
            report["sanity_checks"]["perturbation_bounds"]["status"] = "FAIL"
        elif mutation == "size":
            report["num_samples"] = 10
        elif mutation == "protocol":
            report["metadata"]["config"]["evaluation"]["restarts"] = 2
        elif mutation == "settings":
            report["metadata"]["config"]["training"]["validate_robust"] = True
            report["provenance"]["training_config"]["training"]["validate_robust"] = True
        else:
            del report["provenance"]
        target.write_text(json.dumps(report), encoding="utf-8")
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        read_cohort(path, "multiseed", 10000)


def test_pareto_cli_keeps_tied_nondominated_points(tmp_path, monkeypatch):
    manifest, _ = _cohort_manifest(tmp_path, pareto=True)
    output = tmp_path / "pareto output"
    _aggregate_cli("aggregate_pareto", manifest, output, monkeypatch)
    csv_path = output / "trades_beta_pareto.csv"
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    assert [float(x["beta"]) for x in rows] == [1, 3, 6, 10]
    assert [x["nondominated"] for x in rows] == ["False", "True", "True", "True"]
    assert b"\r" not in csv_path.read_bytes()
    assert b"\r" not in (output / "trades_beta_pareto.md").read_bytes()
    assert (output / "trades_beta_pareto.png").is_file()


def test_l2_aggregation_requires_reused_erm_and_l2_validation(tmp_path, monkeypatch):
    manifest_path, multiseed = _cohort_manifest(tmp_path)
    manifest = {"schema_version": 1, "kind": "l2", "required_seed": 42, "runs": []}
    for row in multiseed["runs"]:
        if row["seed"] != 42:
            continue
        base = tmp_path / row["report"]
        report = json.loads(base.read_text(encoding="utf-8"))
        report["metadata"]["config"]["evaluation"].update(norm="L2", eps=0.5)
        report["robust_acc"]["fgm_l2"] = report["robust_acc"].pop("fgsm")
        report["epsilon_curves"]["pgd20"][1]["epsilon"] = 0.5
        if row["method"] == "erm":
            manifest["erm_linf_report"] = base.name
        else:
            attack = {"norm": "L2", "eps": 0.5}
            report["metadata"]["config"]["training"]["attack"] = attack
            cfg = report["provenance"]["training_config"]
            cfg["training"]["attack"] = attack
            cfg["evaluation"]["validation_attack"] = attack
        target = tmp_path / f"l2-{base.name}"
        target.write_text(json.dumps(report), encoding="utf-8")
        manifest["runs"].append({**row, "report": target.name})
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    output = tmp_path / "l2"
    _aggregate_cli("aggregate_ablations", manifest_path, output, monkeypatch, "--kind", "l2")
    csv_bytes = (output / "l2_comparison.csv").read_bytes()
    assert b"\r" not in csv_bytes and b"fgm_l2" in csv_bytes
    assert (output / "l2_robustness_curves.png").is_file()
    target = tmp_path / manifest["runs"][0]["report"]
    report = json.loads(target.read_text(encoding="utf-8"))
    report["provenance"]["checkpoint_sha256"] = "f" * 64
    target.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="reuse the checkpoint"):
        read_cohort(manifest_path, "l2", 10000)
    report["provenance"]["checkpoint_sha256"] = "0" * 64
    target.write_text(json.dumps(report), encoding="utf-8")
    target = tmp_path / manifest["runs"][1]["report"]
    report = json.loads(target.read_text(encoding="utf-8"))
    report["provenance"]["training_config"]["evaluation"]["validation_attack"]["norm"] = "Linf"
    target.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="training and validation attacks"):
        read_cohort(manifest_path, "l2", 10000)


def test_ema_aggregation_checks_export_and_matches_baseline(tmp_path, monkeypatch):
    manifest_path, multiseed = _cohort_manifest(tmp_path)
    manifest = {"schema_version": 1, "kind": "ema", "required_seed": 42, "runs": []}
    for row in multiseed["runs"]:
        if row["seed"] != 42 or row["method"] == "erm":
            continue
        report = json.loads((tmp_path / row["report"]).read_text(encoding="utf-8"))
        manifest["runs"].append({**row, "ema": False})
        averaging = {"enabled": True, "decay": 0.999, "warmup": True}
        report["metadata"]["config"]["training"]["ema"] = averaging
        provenance = report["provenance"]
        provenance["training_config"]["training"]["ema"] = averaging
        provenance["ema_weights_exported"] = True
        provenance["checkpoint_sha256"] = f"{100 + len(manifest['runs']):064x}"
        report["robust_acc"]["autoattack"] += 0.025
        target = tmp_path / f"ema-{row['report']}"
        target.write_text(json.dumps(report), encoding="utf-8")
        manifest["runs"].append({**row, "report": target.name, "ema": True})
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    output = tmp_path / "ema"
    _aggregate_cli("aggregate_ablations", manifest_path, output, monkeypatch, "--kind", "ema")
    csv_bytes = (output / "ema_comparison.csv").read_bytes()
    assert b"\r" not in csv_bytes and csv_bytes.count(b",2.50000000") == 2
    assert b"\r" not in (output / "ema_comparison.md").read_bytes()
    target = tmp_path / manifest["runs"][1]["report"]
    report = json.loads(target.read_text(encoding="utf-8"))
    report["provenance"]["ema_weights_exported"] = False
    target.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="exported weights disagree"):
        read_cohort(manifest_path, "ema", 10000)


def test_kaggle_installs_pinned_autoattack_after_robustbench(tmp_path):
    path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_stage_b_runner.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "stage-b-prepare")
    source = "".join(cell["source"])
    install_block = source[source.index("if INSTALL_DEPS:"):source.index("\ndef sha256(")]
    calls = []
    namespace = {
        "INSTALL_DEPS": True, "RUN_MODE": "eval_only", "external": True, "scratch": tmp_path,
        "torch": SimpleNamespace(__version__="2.6.0+cu124"),
        "torchvision": SimpleNamespace(__version__="0.21.0+cu124"),
        "effective": {"evaluation": {"autoattack": True}}, "run_project": lambda *args: calls.append(args),
    }
    exec(install_block, namespace)
    assert calls[2][-1] == "requirements-robustbench.txt"
    assert calls[3] == ("-m", "pip", "install", "--no-deps", "-r", "requirements-autoattack.txt")
    assert calls[4] == ("-c", "from robustbench.utils import load_model")


@pytest.mark.parametrize("completed", [True, False])
def test_kaggle_l2_uses_completed_erm_checkpoint_and_separate_report(tmp_path, monkeypatch, completed):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    repo = Path(__file__).resolve().parents[1]
    path = repo / "notebooks" / "kaggle_stage_b_runner.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    previous = tmp_path / "previous version"
    namespace = {
        "sys": sys, "Path": Path, "json": json, "yaml": yaml, "hashlib": hashlib,
        "shutil": shutil, "repo_dir": repo, "scratch": scratch,
        "torch": SimpleNamespace(__version__="2.6.0", version=SimpleNamespace(cuda="12.4"),
                                 cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                                      get_device_name=lambda _: "T4")),
        "torchvision": SimpleNamespace(__version__="0.21.0"),
        "CONFIG": "configs/cifar10_erm.yaml", "EXP_ID": "stageb-linf-base-erm-s42",
        "SEED": 42, "COMMIT_SHA": "e" * 40, "STOP_AFTER_EPOCH": None, "RUN_MODE": "eval_only",
        "EVAL_NORM": "L2", "EVAL_CHECKPOINT": None, "INSTALL_DEPS": False, "MAX_SAMPLES": 10000,
        "RECORD_PROVENANCE": False, "PREVIOUS_OUTPUT_ROOT": previous,
        "output_root": tmp_path / "output", "data_dir": tmp_path / "data",
    }
    exec(cells["stage-b-prepare"], namespace)
    exec(cells["stage-b-run"], namespace)
    calls = []
    namespace["run_project"] = lambda *args: calls.append(args)
    namespace["prepare_data"] = lambda: None
    experiment = namespace["EXP_ID"]
    checkpoint = {
        "epoch": 97, "model_state_dict": {}, "optimizer_state_dict": {},
        "scheduler_state_dict": None, "best_robust_acc": None, "rng_state": capture_rng_state(),
        "metadata": {"git_commit": namespace["COMMIT_SHA"], "seed": 42},
    }
    checkpoint_dir = previous / "checkpoints" / experiment
    paths = [checkpoint_dir / "best_clean.pt", checkpoint_dir / "latest.pt"]
    save_checkpoint(paths[0], checkpoint)
    save_checkpoint(paths[1], {**checkpoint, "epoch": 99 if completed else 98})
    source_manifest = {**namespace["identity"], "files": {
        file.relative_to(previous).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in paths
    }}
    source = previous / "manifests" / f"{experiment}.json"
    source.parent.mkdir()
    source.write_text(json.dumps(source_manifest), encoding="utf-8")
    if not completed:
        with pytest.raises(ValueError, match="completed training checkpoint"):
            namespace["run_experiment"]()
        assert not calls
        return
    namespace["run_experiment"]()
    assert len(calls) == 1
    args = calls[0]
    assert args[0] == "scripts/evaluate.py" and "--record-provenance" in args
    assert Path(args[args.index("--resume") + 1]).name == "best_clean.pt"
    assert args[args.index("--report-dir") + 1].endswith(f"{experiment}-l2")
    evaluated_config = Path(args[args.index("--config") + 1])
    effective = yaml.safe_load(evaluated_config.read_text(encoding="utf-8"))
    assert effective["training"] == namespace["effective"]["training"]
    assert effective["evaluation"]["norm"] == "L2" and effective["evaluation"]["eps"] == 0.5
    manifest = json.loads(namespace["manifest_path"].read_text(encoding="utf-8"))
    assert manifest["config_sha256"] == source_manifest["config_sha256"]
    assert manifest["evaluation_config_sha256"] == hashlib.sha256(evaluated_config.read_bytes()).hexdigest()


def test_cloud_notebook_sources_are_executable_and_colab_passes_seed(tmp_path):
    notebooks = Path(__file__).resolve().parents[1] / "notebooks"
    for name in ("colab_runner.ipynb", "kaggle_stage_b_runner.ipynb"):
        notebook = json.loads((notebooks / name).read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{name}:{cell['id']}", "exec")
    colab = json.loads((notebooks / "colab_runner.ipynb").read_text(encoding="utf-8"))
    calls = []
    namespace = {
        "Path": Path, "drive_root": tmp_path, "data_dir": tmp_path / "data",
        "EXP_ID": "stageb-test", "CONFIG": "config.yaml", "SEED": 43, "RUN_MODE": "train_eval",
        "EVAL_CHECKPOINT": "", "MAX_SAMPLES": 23, "effective": {}, "external": False,
        "RECORD_PROVENANCE": True, "run_project": lambda *args: calls.append(args),
    }
    train_cell = next(c for c in colab["cells"] if "checkpoint_dir = " in "".join(c["source"]))
    eval_cell = next(c for c in colab["cells"] if "evaluation_args = " in "".join(c["source"]))
    exec("".join(train_cell["source"]), namespace)
    # The final visualization block is optional and unrelated to CLI routing.
    evaluation = "".join(eval_cell["source"]).split("summary = ", 1)[0]
    exec(evaluation.split("\n", 1)[1], namespace)
    assert calls[0][0] == "scripts/train.py" and calls[1][0] == "scripts/evaluate.py"
    for command in calls:
        assert command[command.index("--seed") + 1] == "43"
    assert "--record-provenance" in calls[1] and "--max-samples" in calls[1]
