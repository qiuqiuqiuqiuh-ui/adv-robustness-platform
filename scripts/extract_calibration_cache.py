"""Extract fixed CIFAR-10 logits from accepted classifiers without fitting temperatures."""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from adv_platform.attacks import build_attack
from adv_platform.evaluation.calibration import ValidationSplit
from adv_platform.evaluation.pipeline import _installed_revision
from adv_platform.models.resnet_cifar import build_model
from adv_platform.utils.checkpoint import load_checkpoint

SIGMAS = (0.01, 0.02, 0.04)
REPEATS = 4
BUDGET = {"Linf": (8 / 255, 2 / 255), "L2": (0.5, 0.1)}
AA_REVISION = "a39220048b3c9f2cca9a4d3a54604793c68eca7e"
MODEL_IDS = ("M1", "M2", "M3", "M4", "M5")
PARTNERS = {"M1": "M2", "M2": "M3", "M3": "M2", "M4": "M5", "M5": "M4"}
NORMS = {model: "Linf" if model in ("M1", "M2", "M3") else "L2" for model in MODEL_IDS}


@dataclass(frozen=True)
class Domain:
    split: str
    name: str
    n: int
    attack: dict | None = None
    proxy: str | None = None


@dataclass(frozen=True)
class ModelInput:
    weight: Path
    checkpoint_sha256: str
    training_commit: str
    training_seed: int
    norm: str
    model_config: dict
    transfer_proxy: str | None


def sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def model_inputs(manifest: Path) -> tuple[dict[str, ModelInput], bool]:
    """Verify checkpoint bytes and identify frozen paper-v1 manifests."""
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    models = data["models"]
    if data["schema_version"] != 1 or not isinstance(models, dict) or not models:
        raise ValueError("Expected a schema-version 1 manifest with at least one model")
    # The frozen Colab inputs identify each archived report and its Drive source.
    paper_v1 = set(models) == set(MODEL_IDS) and all(
        "report_sha256" in spec and "drive_source" in spec for spec in models.values()
    )
    result = {}
    for model, spec in models.items():
        relative_weight = Path(spec["weight"])
        weight = (manifest.parent / relative_weight).resolve()
        proxy = PARTNERS[model] if paper_v1 else spec.get("transfer_proxy")
        if paper_v1 and (spec["training_seed"] != 42 or spec["norm"] != NORMS[model]
                         or spec.get("transfer_proxy", proxy) != proxy):
            raise ValueError(f"Frozen paper-v1 model has a different protocol: {model}")
        if (re.fullmatch(r"[A-Za-z0-9_-]+", model) is None
            or relative_weight.is_absolute() or not weight.is_relative_to(manifest.parent.resolve())
            or spec["norm"] not in BUDGET or type(spec["training_seed"]) is not int
            or re.fullmatch(r"[a-f0-9]{40}", spec["training_commit"]) is None
            or (proxy is not None and (proxy == model or proxy not in models))
            or sha256(weight) != spec["checkpoint_sha256"]):
            raise ValueError(f"Invalid model manifest entry or checkpoint checksum for {model}")
        result[model] = ModelInput(weight, spec["checkpoint_sha256"], spec["training_commit"],
                                   spec["training_seed"], spec["norm"], spec["model_config"], proxy)
    return result, paper_v1


def archived_paper_inputs(root: Path) -> dict[str, ModelInput]:
    from paper_v1_evidence import verified_reports

    return {
        entry.model: ModelInput(
            entry.weight, digest, raw["provenance"]["training_commit"], 42,
            entry.norm, raw["metadata"]["config"]["model"], PARTNERS[entry.model],
        )
        for entry, raw, _, digest in verified_reports(root)
        if entry.group in ("K1", "K3") and (entry.model, entry.norm) != ("M1", "L2")
    }


def pgd(norm: str, steps: int) -> dict:
    eps, alpha = BUDGET[norm]
    return {"name": "pgd", "norm": norm, "eps": eps, "alpha": alpha,
            "steps": steps, "random_start": True, "restarts": 1}


def domains(norm: str, group: str, test_size: int, aa_size: int, transfer_proxy: str | None):
    eps, _ = BUDGET[norm]
    if group in ("base", "all"):
        other = "L2" if norm == "Linf" else "Linf"
        single = ({"name": "fgsm", "eps": eps} if norm == "Linf" else {
            **pgd(norm, 1), "alpha": eps, "random_start": False,
        })
        yield Domain("val", "clean", 5000)
        yield Domain("val", "pgd10_native", 5000, pgd(norm, 10))
        yield Domain("test", "clean", test_size)
        yield Domain("test", "fgsm" if norm == "Linf" else "fgm_l2", test_size, single)
        yield Domain("test", "pgd20_native", test_size, pgd(norm, 20))
        if transfer_proxy is not None:
            yield Domain("test", "transfer_pgd20", test_size, pgd(norm, 20), transfer_proxy)
        yield Domain("test", "cross_norm_pgd20", test_size, pgd(other, 20))
    if group in ("strong", "all"):
        yield Domain("test", "autoattack_native", aa_size,
                     {"name": "autoattack", "norm": norm, "eps": eps, "seed": 4205})


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def noisy_features(model, pixels, logits, generator):
    """Return [N,4] absolute probability changes per sigma with shared standard noise."""
    reference_class = logits.argmax(dim=1, keepdim=True)
    reference = logits.softmax(dim=1).gather(1, reference_class).squeeze(1)
    replicates = {f"sigma_{sigma:.2f}": [] for sigma in SIGMAS}
    for _ in range(REPEATS):
        noise = torch.randn(pixels.shape, device=pixels.device, generator=generator)
        for sigma in SIGMAS:
            trial = model((pixels + sigma * noise).clamp(0, 1))
            probability = trial.softmax(dim=1).gather(1, reference_class).squeeze(1)
            replicates[f"sigma_{sigma:.2f}"].append((probability - reference).abs())
    return {sigma: torch.stack(items, dim=1).cpu() for sigma, items in replicates.items()}


def extract(model, source, dataset, ids, domain, device, batch_size):
    settings = domain.attack
    if settings and settings["name"] == "autoattack":
        settings = {**settings, "batch_size": batch_size}
    attack = build_attack(settings) if settings else None
    if settings:
        torch.manual_seed(4203)
    generator = torch.Generator(device=device).manual_seed(4204)
    loader = DataLoader(Subset(dataset, ids), batch_size=batch_size, shuffle=False)
    logits, labels, components = [], [], {f"sigma_{sigma:.2f}": [] for sigma in SIGMAS}
    baseline_time = instability_time = 0.0
    max_distance = 0.0
    for pixels, target in loader:
        pixels, target = pixels.to(device), target.to(device)
        inputs = attack.generate(source, pixels, target) if attack is not None else pixels
        if settings:
            norm = settings.get("norm", "Linf")
            distance = (inputs - pixels).flatten(1).norm(p=float("inf") if norm == "Linf" else 2, dim=1)
            max_distance = max(max_distance, distance.max().item())
            if max_distance > settings["eps"] + 1e-5 or not ((inputs >= 0) & (inputs <= 1)).all():
                raise ValueError(f"Out-of-protocol pixels for {domain.name}")
        _synchronize(device)
        start = perf_counter()
        with torch.no_grad():
            output = model(inputs)
        _synchronize(device)
        middle = perf_counter()
        local = noisy_features(model, inputs, output, generator)
        _synchronize(device)
        baseline_time += middle - start
        instability_time += perf_counter() - middle
        logits.append(output.cpu())
        labels.append(target.cpu())
        for key, values in local.items():
            components[key].append(values)
    increments = {key: torch.cat(values) for key, values in components.items()}
    result = {"logits": torch.cat(logits), "labels": torch.cat(labels), "sample_ids": torch.tensor(ids),
              "instability": {key: value.mean(1) for key, value in increments.items()},
              "instability_samples": increments}
    if result["logits"].shape != (len(ids), 10) or not torch.isfinite(result["logits"]).all():
        raise ValueError(f"Malformed logits for {domain.name}")
    timing = {"base_forward_seconds": baseline_time,
              "joint_12_neighbor_seconds": instability_time, "max_perturbation": max_distance}
    return result, timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--model-manifest", type=Path)
    sources.add_argument("--root", type=Path, help="Read accepted paper-v1 inputs from a local archive")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", help="Model IDs to extract; defaults to all manifest entries")
    parser.add_argument("--group", choices=("base", "strong", "all"), default="base")
    parser.add_argument("--test-size", type=int, default=10000)
    parser.add_argument("--aa-size", type=int,
                        help="AutoAttack sample count; defaults to --test-size (paper v1: 2000)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--autoattack-site", type=Path)
    args = parser.parse_args()
    refs, paper_v1 = model_inputs(args.model_manifest) if args.model_manifest else (
        archived_paper_inputs(args.root), True
    )
    default_aa_size = 2000 if paper_v1 else args.test_size
    aa_size = default_aa_size if args.aa_size is None else args.aa_size
    if not (0 < aa_size <= args.test_size <= 10000 and args.batch_size > 0):
        parser.error("Require 0 < aa-size <= test-size <= 10000 and positive batch size")
    if args.autoattack_site:
        sys.path.append(str(args.autoattack_site.resolve()))
    revision = _installed_revision("autoattack")
    if args.group != "base" and revision != AA_REVISION:
        parser.error(f"Strong-attack group requires AutoAttack revision {AA_REVISION}")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    selected = args.models or (MODEL_IDS if paper_v1 else list(refs))
    if missing := set(selected) - refs.keys():
        parser.error(f"Unknown manifest model IDs: {', '.join(sorted(missing))}")
    train, test = (datasets.CIFAR10(args.data, train=part, transform=transforms.ToTensor())
                   for part in (True, False))

    def load(ref: ModelInput):
        state = load_checkpoint(ref.weight)
        network = build_model(**ref.model_config)
        network.load_state_dict(state["model_state_dict"], strict=True)
        return network.to(device).eval()

    for model_id in selected:
        entry = refs[model_id]
        model = load(entry)
        proxy = load(refs[entry.transfer_proxy]) if args.group != "strong" and entry.transfer_proxy else None
        for domain in domains(entry.norm, args.group, args.test_size, aa_size, entry.transfer_proxy):
            ids = list(ValidationSplit.cifar10(seed=entry.training_seed).indices
                       if domain.split == "val" else range(domain.n))
            out = args.output / model_id / domain.split / domain.name
            data_path, meta_path = out / "values.pt", out / "manifest.json"
            meta = {"schema_version": 1, "model_id": model_id, "checkpoint_sha256": entry.checkpoint_sha256,
                    "training_seed": entry.training_seed, "split": domain.split, "domain": domain.name,
                    "source_partition": "cifar10/train" if domain.split == "val" else "cifar10/test",
                    "attack_config": ({**domain.attack, "batch_size": args.batch_size}
                                      if domain.attack else None),
                    "proxy_checkpoint_sha256": refs[domain.proxy].checkpoint_sha256 if domain.proxy else None,
                    "n": domain.n, "batch_size": args.batch_size, "noise_sigmas": list(SIGMAS),
                    "noise_repeats": REPEATS, "noise_seed": 4204, "pgd_seed": 4203,
                    "git_commit": entry.training_commit,
                    "extractor_sha256": sha256(Path(__file__)),
                    "device": str(device),
                    "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                    "autoattack_revision": revision if domain.name == "autoattack_native" else None}
            if meta_path.is_file() and data_path.is_file():
                old = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(old.get(key) == value for key, value in meta.items()) and old["sha256"] == sha256(data_path):
                    print(f"{model_id} {domain.split}/{domain.name} verified existing", flush=True)
                    continue
                raise ValueError(f"Existing cache uses a different or corrupted protocol: {out}")
            started = perf_counter()
            result, timing = extract(model, proxy if domain.proxy else model,
                                     train if domain.split == "val" else test,
                                     ids, domain, device, args.batch_size)
            out.mkdir(parents=True, exist_ok=True)
            temporary = data_path.with_suffix(".partial")
            torch.save(result, temporary)
            os.replace(temporary, data_path)
            meta.update(timing, sha256=sha256(data_path), wall_seconds=perf_counter() - started)
            temporary = meta_path.with_suffix(".partial")
            temporary.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, meta_path)
            print(f"{model_id} {domain.split}/{domain.name} N={len(ids)} {meta['wall_seconds']:.1f}s", flush=True)
        del model, proxy


if __name__ == "__main__":
    main()
