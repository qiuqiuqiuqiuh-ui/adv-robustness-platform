import hashlib
import json

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from scripts.extract_calibration_cache import (
    MODEL_IDS,
    NORMS,
    PARTNERS,
    Domain,
    domains,
    extract,
    model_inputs,
)


def test_manifest_verifies_weights_and_declared_transfer_proxy(tmp_path):
    weight = tmp_path / "model.pt"
    payload = b"fixture weights for a hash-only test"
    weight.write_bytes(payload)
    config = {"name": "resnet18_cifar", "num_classes": 10, "normalized": True}
    model = {"weight": weight.name, "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
             "training_commit": "a" * 40, "training_seed": 43, "norm": "Linf", "model_config": config}
    data = {"schema_version": 1, "models": {"example": {**model, "transfer_proxy": "peer"}, "peer": model}}
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    models, paper_v1 = model_inputs(manifest)
    assert not paper_v1
    assert models["example"].training_seed == 43
    assert models["example"].transfer_proxy == "peer"
    transfer = [d for d in domains("Linf", "all", 7, 5, models["example"].transfer_proxy) if d.proxy]
    assert [(d.n, d.name, d.proxy) for d in transfer] == [(7, "transfer_pgd20", "peer")]
    assert all(d.proxy is None for d in domains("L2", "base", 7, 5, None))
    weight.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        model_inputs(manifest)


def test_frozen_paper_manifest_keeps_all_forty_cache_domains(tmp_path):
    weight = tmp_path / "model.pt"
    weight.write_bytes(b"fixture")
    models = {
        model: {
            "weight": weight.name,
            "checkpoint_sha256": hashlib.sha256(b"fixture").hexdigest(),
            "report_sha256": "b" * 64,
            "drive_source": f"archive/{model}.pt",
            "training_commit": "a" * 40,
            "training_seed": 42,
            "norm": NORMS[model],
            "model_config": {},
        }
        for model in MODEL_IDS
    }
    manifest = tmp_path / "paper.json"
    manifest.write_text(json.dumps({"schema_version": 1, "models": models}), encoding="utf-8")
    refs, paper_v1 = model_inputs(manifest)
    assert paper_v1
    assert {model: ref.transfer_proxy for model, ref in refs.items()} == PARTNERS
    all_domains = [
        domain
        for ref in refs.values()
        for domain in domains(ref.norm, "all", 10000, 2000, ref.transfer_proxy)
    ]
    assert len(all_domains) == 40
    assert [domain.n for domain in all_domains if domain.name == "autoattack_native"] == [2000] * 5


def test_clean_cpu_extraction_preserves_sample_order():
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 10)).eval()
    pixels = torch.linspace(0, 1, 36).reshape(3, 3, 2, 2)
    labels = torch.tensor([1, 2, 3])
    ids = [2, 0, 1]
    values, timing = extract(model, model, TensorDataset(pixels, labels), ids,
                             Domain("test", "clean", len(ids)), torch.device("cpu"), batch_size=2)
    torch.testing.assert_close(values["logits"], model(pixels[ids]).detach())
    torch.testing.assert_close(values["labels"], labels[ids])
    assert values["sample_ids"].tolist() == ids
    assert values["instability_samples"]["sigma_0.02"].shape == (3, 4)
    assert timing["max_perturbation"] == 0.0
