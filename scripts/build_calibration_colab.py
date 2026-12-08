"""Package the practice-paper experiment into a self-contained Colab notebook."""

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

from paper_v1_evidence import AA_REVISION, verified_reports

DRIVE_INPUTS = {
    "M1": "stage_b_notebooks/stage-b-k1-erm-s42-e100-best-clean.pt",
    "M2": "paper-v1-colab-20261204/paper-v1-M2-k1-pgd-at-s42-best-robust.pt",
    "M3": "paper-v1-colab-20261204/paper-v1-M3-k1-trades-s42-best-robust.pt",
    "M4": ("colab_stage_b/k3-pgd-at-l2-s42-t4-a100-from-e072/checkpoints/"
           "stageb-l2-base-pgd_at-s42/best_robust.pt"),
    "M5": ("colab_stage_b/k3-trades-l2-s42-a100-e100/checkpoints/"
           "stageb-l2-base-trades-s42/best_robust.pt"),
}
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
BASE_COMMIT = "9e14b6bd8482940d941a2a2aca7d6b2f1cc9b920"
BASE_BUNDLE = "stage-b-source-9e14b6bd.bundle"
BASE_BUNDLE_SHA256 = "c6d558bacc4c1dca590629056fb642d4166382baff54c9d2ca074446855ac518"
SCRIPTS = ("extract_calibration_cache.py", "paper_v1_evidence.py", "run_calibration_benchmark.py")

BOOT = '''from google.colab import drive
from pathlib import Path
import base64
import hashlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
import torch
import torchvision

if not torch.cuda.is_available():
    raise RuntimeError("Select a Colab GPU runtime and restart.")
gpu = torch.cuda.get_device_name(0)
print("COLAB_GPU", gpu, torch.__version__, torchvision.__version__, flush=True)
drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/adv-robustness-exp")
folder = project / "paper-v1-colab-20261204"
if not folder.is_dir():
    raise FileNotFoundError(folder)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def checked_copy(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or digest(target) != expected:
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(source, partial)
        if digest(partial) != expected:
            raise ValueError(f"SHA-256 mismatch for {source}")
        os.replace(partial, target)

def write_json(path, payload):
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf-8")
    os.replace(partial, path)

bundle = base64.b64decode(SOURCE_ZIP)
if hashlib.sha256(bundle).hexdigest() != SOURCE_SHA256:
    raise ValueError("Embedded source hash mismatch")
scratch = Path("/content/paper_calibration_v1")
repo = scratch / SOURCE_SHA256[:16]
repo.mkdir(parents=True, exist_ok=True)
base = scratch / BASE_BUNDLE
checked_copy(project / "stage_b_notebooks" / BASE_BUNDLE, base, BASE_BUNDLE_SHA256)
if not (repo / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    subprocess.run(["git", "fetch", "--quiet", str(base), "HEAD"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=repo, check=True)
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != BASE_COMMIT:
    raise ValueError("Frozen Stage B commit mismatch")
with zipfile.ZipFile(io.BytesIO(bundle)) as source:
    source.extractall(repo)

for model, spec in INPUTS["models"].items():
    checked_copy(project / spec["drive_source"], scratch / spec["weight"],
                 spec["checkpoint_sha256"])
    print("CHECKPOINT_VERIFIED", model, spec["checkpoint_sha256"], flush=True)
manifest = scratch / "models.json"
write_json(manifest, INPUTS)
data = scratch / "data"
checked_copy(project / "data_cache/cifar-10-python.tar.gz", data / "cifar-10-python.tar.gz",
             CIFAR_SHA256)
for train, size in ((True, 50000), (False, 10000)):
    if len(torchvision.datasets.CIFAR10(data, train=train, download=True)) != size:
        raise ValueError("Unexpected CIFAR-10 size")

def autoattack_revision():
    try:
        desc = importlib.metadata.distribution("autoattack").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    return json.loads(desc).get("vcs_info", {}).get("commit_id") if desc else None

if autoattack_revision() != AUTOATTACK_REVISION:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--force-reinstall",
                    f"git+https://github.com/fra31/auto-attack.git@{AUTOATTACK_REVISION}"],
                   check=True)
if autoattack_revision() != AUTOATTACK_REVISION:
    raise ValueError("Unexpected AutoAttack installation")

identity = {
    "source_sha256": SOURCE_SHA256, "base_commit": BASE_COMMIT, "gpu": gpu,
    "torch": str(torch.__version__),
    "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
    "autoattack_revision": AUTOATTACK_REVISION, "test_n": 10000, "val_n": 5000,
    "autoattack_n": 2000, "batch_size": 128, "models": INPUTS["models"],
}
slug = re.sub(r"[^a-zA-Z0-9]+", "-", gpu).strip("-").lower()
key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
run = folder / "runs" / f"{slug}-{key}"
run.mkdir(parents=True, exist_ok=True)
identity_path = run / "run_manifest.json"
if identity_path.is_file() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
    raise ValueError("This output directory has a different run identity")
write_json(identity_path, identity)
cache = run / "caches"
tables = run / "tables"
env = {**os.environ, "PYTHONPATH": str(repo / "src"), "PYTHONUNBUFFERED": "1"}
print("PAPER_PREFLIGHT_READY", run, flush=True)
'''

RUN = '''def launch(step, script, arguments):
    log = run / f"{step}.log"
    command = [sys.executable, "-u", str(repo / "scripts" / script), *arguments]
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        with subprocess.Popen(command, cwd=repo, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
            time.sleep(2)
            if child.poll() is None:
                print(f"PAPER_{step.upper()}_STARTED", child.pid, run, flush=True)
            assert child.stdout is not None
            for line in child.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)

launch("cache", "extract_calibration_cache.py", [
    "--model-manifest", str(manifest), "--data", str(data), "--output", str(cache),
    "--device", "cuda:0", "--group", "all", "--test-size", "10000", "--aa-size", "2000",
    "--batch-size", "128",
])
launch("tables", "run_calibration_benchmark.py", ["--cache", str(cache), "--output", str(tables)])

domains = ("clean", "pgd20_native", "autoattack_native", "transfer_pgd20", "cross_norm_pgd20")
expected = set()
for model, spec in INPUTS["models"].items():
    for name in ("clean", "pgd10_native"):
        expected.add(f"{model}/val/{name}")
    single = "fgsm" if spec["norm"] == "Linf" else "fgm_l2"
    for name in (*domains, single):
        expected.add(f"{model}/test/{name}")
cache_records = {}
for entry in sorted(expected):
    meta = json.loads((cache / entry / "manifest.json").read_text(encoding="utf-8"))
    assert digest(cache / entry / "values.pt") == meta["sha256"], entry
    expected_n = 5000 if "/val/" in entry else 2000 if entry.endswith("autoattack_native") else 10000
    assert meta["n"] == expected_n, entry
    cache_records[entry] = meta["sha256"]
root = run / "completed"
root.mkdir(exist_ok=True)
archive_local = scratch / f"paper-v1-{key}.zip"
with zipfile.ZipFile(archive_local, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
    archive.write(identity_path, identity_path.name)
    for group in (cache, tables):
        for file in sorted(group.rglob("*")):
            if file.is_file() and file.suffix != ".partial":
                archive.write(file, file.relative_to(run).as_posix())
archive_sha = digest(archive_local)
checked_copy(archive_local, root / "results.zip", archive_sha)
write_json(root / "completion.json", {
    "status": "COMPLETE", "n_caches": len(cache_records), "caches": cache_records,
    "result_sha256": archive_sha,
})
print("PAPER_V1_COMPLETE", root, archive_sha, flush=True)
'''


def source_zip(worktree: Path) -> bytes:
    buffer = io.BytesIO()
    sources = [worktree / "src/adv_platform/evaluation/calibration.py"]
    sources.extend(worktree / "scripts" / filename for filename in SCRIPTS)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sources:
            name = path.relative_to(worktree).as_posix()
            spec = zipfile.ZipInfo(name)
            spec.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(spec, path.read_bytes())
    return buffer.getvalue()


def code(source: str) -> dict:
    compile(source, "<practice-paper-colab>", "exec")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def build(root: Path, worktree: Path, notebook: Path) -> None:
    models = {}
    for entry, raw, report_hash, weight_hash in verified_reports(root):
        if entry.group == "Colab" or (entry.model == "M1" and entry.norm == "L2"):
            continue
        models[entry.model] = {
            "drive_source": DRIVE_INPUTS[entry.model], "weight": f"weights/{entry.model}.pt",
            "checkpoint_sha256": weight_hash, "report_sha256": report_hash,
            "training_commit": raw["provenance"]["training_commit"], "training_seed": 42,
            "norm": entry.norm, "model_config": raw["metadata"]["config"]["model"],
        }
    if set(models) != set(DRIVE_INPUTS):
        raise ValueError("Expected exactly the five accepted paper models")
    packed = source_zip(worktree)
    payload = base64.b64encode(packed).decode("ascii")
    setup = (
        f"INPUTS = {dict(schema_version=1, models=models)!r}\n"
        f"CIFAR_SHA256 = {CIFAR_SHA256!r}\n"
        f"BASE_COMMIT = {BASE_COMMIT!r}\n"
        f"BASE_BUNDLE = {BASE_BUNDLE!r}\n"
        f"BASE_BUNDLE_SHA256 = {BASE_BUNDLE_SHA256!r}\n"
        f"AUTOATTACK_REVISION = {AA_REVISION!r}\n"
        f"SOURCE_SHA256 = {hashlib.sha256(packed).hexdigest()!r}\n"
        f"SOURCE_ZIP = {payload!r}\n"
    )
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Practice-paper v1 · CIFAR-10 sample-level calibration\n",
            "Colab GPU inference only. Use Run all and mount the project's private Drive.\n",
            "Five accepted checkpoints, deterministic validation, full ordinary test domains and "
            "the predeclared 2,000-image AutoAttack prefix. Refer to the completion marker.\n",
        ]},
        code(setup + BOOT),
        code(RUN),
    ]
    document = {
        "cells": cells, "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                     "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
    }
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Verified five model hashes and compiled {len(cells) - 1} code cells: {notebook}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), Path(__file__).resolve().parents[1], args.output.resolve())
