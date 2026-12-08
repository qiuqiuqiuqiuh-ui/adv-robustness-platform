"""Verify and reproduce the completed practice-paper Colab results."""

import argparse
import ast
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from extract_calibration_cache import MODEL_IDS, NORMS, PARTNERS, SIGMAS, domains
from paper_v1_evidence import AA_REVISION, read_json, sha256
from run_calibration_benchmark import benchmark, read_cache
from torchvision.datasets import CIFAR10

from adv_platform.evaluation.calibration import ValidationSplit

TABLE_FILES = (
    "method_metrics.csv", "inference_cost.csv", "sensitivity.csv", "reliability.csv",
    "risk_coverage.csv", "fit_parameters.json",
)
INDEX_FIELDS = {
    "method_metrics.csv": ("model", "domain", "method"),
    "inference_cost.csv": ("model", "domain"),
    "sensitivity.csv": ("model", "domain", "parameter", "value"),
    "reliability.csv": ("model", "domain", "method", "bin"),
    "risk_coverage.csv": ("model", "domain", "method", "coverage"),
}


def unpack(receipt: Path) -> tuple[Path, dict, dict]:
    seal = read_json(receipt / "completion.json")
    source = receipt / "results.zip"
    expected = {
        f"{model}/{domain.split}/{domain.name}": (model, domain)
        for model in MODEL_IDS for domain in domains(NORMS[model], "all", 10000, 2000, PARTNERS[model])
    }
    if (seal["status"] != "COMPLETE" or seal["n_caches"] != 40 or set(seal["caches"]) != set(expected)
        or sha256(source) != seal["result_sha256"]):
        raise ValueError("Completion status, cache inventory or ZIP digest mismatch")
    expected_paths = {"run_manifest.json", *(f"tables/{name}" for name in TABLE_FILES)}
    expected_paths.update(f"caches/{name}/{file}" for name in expected
                          for file in ("manifest.json", "values.pt"))
    output = receipt / "original"
    with ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(expected_paths) or set(names) != expected_paths:
            raise ValueError("ZIP has missing, duplicate or unexpected members")
        for name in sorted(expected_paths):
            raw = archive.read(name)
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if destination.read_bytes() != raw:
                    raise ValueError(f"Existing local original differs from Colab: {name}")
            else:
                destination.write_bytes(raw)
    return output, seal, expected


def check_caches(root: Path, packed: Path, seal: dict, expected: dict, published: dict):
    identity = read_json(packed / "run_manifest.json")
    launch = read_json(root / "outputs/practice-paper/v1/colab/launch_receipt.json")
    notebook = (root / "outputs/practice-paper/v1/colab"
                / "Practice_Paper_V1_Sample_Calibration_20261204.ipynb")
    if sha256(notebook) != launch["notebook_sha256"]:
        raise ValueError("Local submitted notebook bytes differ from the launch receipt")
    source = "".join(read_json(notebook)["cells"][1]["source"])
    literals = {}
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
            identifier = statement.targets[0].id
            if identifier in ("SOURCE_SHA256", "SOURCE_ZIP", "INPUTS", "BASE_COMMIT"):
                literals[identifier] = ast.literal_eval(statement.value)
    archive_hash = hashlib.sha256(base64.b64decode(literals["SOURCE_ZIP"])).hexdigest()
    if (
        identity["gpu"] != launch["observed_gpu"] or identity["torch"] != launch["torch"]
        or identity["torchvision"] != launch["torchvision"]
        or identity["source_sha256"] != archive_hash or archive_hash != literals["SOURCE_SHA256"]
        or identity["base_commit"] != literals["BASE_COMMIT"]
        or identity["models"] != literals["INPUTS"]["models"]
        or identity["autoattack_revision"] != AA_REVISION or identity["batch_size"] != 128
        or [identity["val_n"], identity["test_n"], identity["autoattack_n"]] != [5000, 10000, 2000]
        or set(identity["models"]) != set(MODEL_IDS)
    ):
        raise ValueError("Unexpected Colab run identity")
    data = root / "outputs/stage-b-tools/robustbench-cpu/cifar10"
    labels = {split: torch.tensor(CIFAR10(data, train=split == "val").targets)
              for split in ("val", "test")}
    val_ids = torch.tensor(ValidationSplit.cifar10(seed=42).indices)
    times = []
    for name, (model, domain) in expected.items():
        spec = identity["models"][model]
        checkpoint = spec["checkpoint_sha256"]
        expected_source = published[model]
        if (checkpoint != expected_source["checkpoint_sha256"]
            or spec["report_sha256"] != expected_source["report_sha256"]
            or spec["training_commit"] != expected_source["training_commit"]):
            raise ValueError(f"Colab model differs from accepted local evidence: {model}")
        meta, values = read_cache(packed / "caches", model, domain.split, domain.name)
        attack = {**domain.attack, "batch_size": 128} if domain.attack else None
        proxy = identity["models"][domain.proxy]["checkpoint_sha256"] if domain.proxy else None
        limit = domain.attack["eps"] if domain.attack else 0.0
        ids = val_ids if domain.split == "val" else torch.arange(domain.n)
        if (
            meta["n"] != domain.n or meta["sha256"] != seal["caches"][name]
            or meta["checkpoint_sha256"] != checkpoint or meta["attack_config"] != attack
            or meta["noise_sigmas"] != list(SIGMAS) or meta["noise_repeats"] != 4
            or meta["noise_seed"] != 4204 or meta["pgd_seed"] != 4203
            or meta["proxy_checkpoint_sha256"] != proxy or meta["gpu_name"] != identity["gpu"]
            or meta["torch"] != identity["torch"] or meta["torchvision"] != identity["torchvision"]
            or meta["autoattack_revision"] != (AA_REVISION if domain.name == "autoattack_native" else None)
            or not 0 <= meta["max_perturbation"] <= limit + 1e-5
            or not torch.equal(values["sample_ids"], ids)
            or not torch.equal(values["labels"], labels[domain.split][ids])
            or not torch.isfinite(values["logits"]).all()
        ):
            raise ValueError(f"Sample order, labels, scope, perturbation record or provenance mismatch: {name}")
        times.append({"scope": name, "n": domain.n, "seconds": meta["wall_seconds"]})
    return identity, times


def rows(path: Path, keys: tuple[str, ...]) -> dict:
    with path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    keyed = {tuple(record[field] for field in keys): record for record in records}
    if len(records) != len(keyed):
        raise ValueError(f"Duplicate result keys: {path}")
    return keyed


def compare(original: Path, replay: Path) -> dict:
    summaries = {}
    for name, keys in INDEX_FIELDS.items():
        a, b = (rows(folder / name, keys) for folder in (original, replay))
        largest, exact, above = {}, 0, 0
        if set(a) == set(b):
            for key, expected in a.items():
                for field, original_value in expected.items():
                    replayed_value = b[key][field]
                    if original_value == replayed_value:
                        continue
                    error = abs(float(original_value) - float(replayed_value))
                    if not math.isfinite(error):
                        raise ValueError(f"Invalid metric difference in {name}")
                    largest[field] = max(largest.get(field, 0.0), error)
                    exact += 1
                    above += int(error > 1e-6)
        summaries[name] = {
            "cloud_rows": len(a), "cpu_rows": len(b), "keys_match": set(a) == set(b),
            "nonidentical_cells": exact, "cells_above_1e-6": above,
            "max_absolute_by_field": largest,
        }
    return summaries


def main(root: Path, receipt: Path, replay: Path) -> None:
    torch.set_num_threads(2)
    packed, seal, expected = unpack(receipt)
    table = root / "outputs/practice-paper/v1/tables/report_provenance.csv"
    with table.open(newline="", encoding="utf-8") as stream:
        published = {row["model"]: row for row in csv.DictReader(stream)
                     if row["group"] != "Colab" and (row["model"] != "M1" or row["norm"] == "Linf")}
    identity, times = check_caches(root, packed, seal, expected, published)
    cache_rows = sum(row["n"] for row in times)
    print(f"Verified {len(expected)} caches, {cache_rows:,} cache rows and official CIFAR-10 labels.",
          flush=True)
    benchmark(packed / "caches", replay, ["M2", "M3", "M4", "M5"])
    summary = compare(packed / "tables", replay)
    matched = all(row["keys_match"] and not row["cells_above_1e-6"] for row in summary.values())
    with (receipt / "cpu_audit.json").open("w", encoding="utf-8") as output:
        json.dump({"status": "COMPLETE" if matched else "REPLAY_MISMATCH",
                   "sha256": seal["result_sha256"], "cache_count": len(expected),
                   "cache_rows": cache_rows, "runtime": identity, "timings": times,
                   "cloud_cpu_comparison": summary}, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(summary, indent=2))
    if not matched:
        raise ValueError("Colab and local results do not match the replay tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    main(args.root.resolve(), args.receipt.resolve(), args.replay.resolve())
