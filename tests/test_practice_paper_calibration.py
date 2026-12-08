from dataclasses import replace

import pytest
import torch
from torch import nn

from adv_platform.data.cifar10 import split_train_val_indices
from adv_platform.evaluation.calibration import (
    ValidationCache,
    ValidationSplit,
    calibration_metrics,
    fit_calibrator,
    instability_from_logits,
    probe_neighborhood,
)


@pytest.fixture
def cached_domains():
    labels = torch.tensor([0, 0, 0, 0])
    validation = ValidationSplit("synthetic/train", (11, 32, 8, 29))
    ids = torch.tensor(validation.indices)
    clean = ValidationCache(
        validation.source_partition, "val", "clean",
        torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, 0.2]]),
        labels, ids, torch.tensor([0.01, 0.02, 0.01, 0.02]),
    )
    adversarial = ValidationCache(
        validation.source_partition, "val", "pgd10", torch.flip(clean.logits, dims=(1,)),
        labels, ids, torch.tensor([0.10, 0.12, 0.10, 0.12]),
    )
    return validation, clean, adversarial


def test_temperature_fits_use_their_declared_domains(cached_domains):
    validation, clean, adversarial = cached_domains
    clean_ts = fit_calibrator("clean_ts", validation=validation, clean=clean)
    adv_ts = fit_calibrator("adv_ts", validation=validation, adversarial=adversarial)
    mix_ts = fit_calibrator("mix_ts", validation=validation, clean=clean, adversarial=adversarial)
    ms_ts = fit_calibrator("ms_ts", validation=validation, clean=clean, adversarial=adversarial)
    assert (clean_ts.temperatures(clean.logits) < 1).all()
    assert (adv_ts.temperatures(adversarial.logits) > 1).all()
    assert (mix_ts.temperatures(clean.logits) > 1).all()
    assert ms_ts.temperatures(clean.logits, clean.instability).unique().numel() > 1
    assert abs(ms_ts.coefficients[2].item()) > 1e-4
    for fit in (clean_ts, adv_ts, mix_ts, ms_ts):
        for domain in (clean, adversarial):
            calibrated = fit.transform(domain.logits, domain.instability)
            assert calibrated.dtype == torch.float64
            assert torch.isfinite(calibrated).all()
            assert torch.equal(calibrated.argmax(1), domain.logits.argmax(1))
    mixed_nll = sum(
        calibration_metrics(mix_ts.transform(domain.logits), domain.labels)["nll"]
        for domain in (clean, adversarial)
    )
    adaptive_nll = sum(
        calibration_metrics(ms_ts.transform(domain.logits, domain.instability), domain.labels)["nll"]
        for domain in (clean, adversarial)
    )
    assert adaptive_nll < mixed_nll
    for fit, domain in ((clean_ts, clean), (adv_ts, adversarial)):
        assert calibration_metrics(fit.transform(domain.logits), domain.labels)["nll"] < (
            calibration_metrics(domain.logits, domain.labels)["nll"]
        )


def test_fit_rejects_test_wrong_probe_and_unpaired_ids(cached_domains):
    validation, clean, adversarial = cached_domains
    with pytest.raises(ValueError, match="clean validation"):
        fit_calibrator("clean_ts", validation=validation, clean=replace(clean, split="test"))
    with pytest.raises(ValueError, match="pgd10 validation"):
        fit_calibrator(
            "adv_ts", validation=validation, adversarial=replace(adversarial, domain="autoattack"),
        )
    with pytest.raises(ValueError, match="source partition and ordered validation IDs"):
        fit_calibrator(
            "clean_ts", validation=validation,
            clean=replace(clean, source_partition="synthetic/test"),
        )
    with pytest.raises(ValueError, match="ordered validation IDs"):
        fit_calibrator(
            "mix_ts", validation=validation, clean=clean,
            adversarial=replace(adversarial, sample_ids=adversarial.sample_ids.flip(0)),
        )
    with pytest.raises(ValueError, match="paired validation labels"):
        fit_calibrator(
            "mix_ts", validation=validation, clean=clean,
            adversarial=replace(adversarial, labels=1 - adversarial.labels),
        )


def test_v1_feature_ablation_uses_only_the_named_input(cached_domains):
    validation, clean, adversarial = cached_domains
    margin = fit_calibrator("margin_only", validation=validation, clean=clean, adversarial=adversarial)
    stability = fit_calibrator(
        "stability_only", validation=validation, clean=clean, adversarial=adversarial,
    )
    assert margin.coefficients.numel() == stability.coefficients.numel() == 2
    assert torch.equal(
        margin.transform(clean.logits), margin.transform(clean.logits, 1 - clean.instability),
    )
    repeated = clean.logits[[0, 0, 0, 0]]
    assert torch.equal(stability.temperatures(repeated, clean.instability),
                       stability.temperatures(clean.logits, clean.instability))


def test_official_training_validation_indices_exclude_fitting_training_ids():
    validation = ValidationSplit.cifar10(seed=43)
    train, val = split_train_val_indices(50000, seed=43)
    assert validation.source_partition == "cifar10/train"
    assert validation.indices == tuple(val)
    assert len(validation.indices) == 5000
    assert set(validation.indices).isdisjoint(train)
    assert validation.indices != ValidationSplit.cifar10(seed=42).indices
    with pytest.raises(ValueError, match="training partition"):
        ValidationSplit("cifar10/test", (11,))


def test_ties_in_aurc_are_independent_of_input_order():
    logits = torch.tensor([[3.0, 0.0], [3.0, 0.0]])
    labels = torch.tensor([0, 1])
    score = calibration_metrics(logits, labels)
    assert score == calibration_metrics(logits.flip(0), labels.flip(0))
    assert score["accuracy"] == score["aurc"] == 0.5
    assert score["ece"] == pytest.approx(score["signed_gap"])
    assert calibration_metrics(logits[:1], labels[:1])["aurc"] == 0.0


def test_instability_tracks_probability_of_base_top_label():
    logits = torch.tensor([[2.0, 0.0]])
    noisy_logits = torch.stack((logits, logits.flip(1)), dim=1)
    expected = (logits.double().softmax(1)[0, 0] - 0.5).item()
    assert instability_from_logits(logits, noisy_logits).item() == pytest.approx(expected)


def test_probe_fit_and_evaluate_separate_cpu_holdout():
    class ToyClassifier(nn.Module):
        def forward(self, images):
            assert images.min() >= 0 and images.max() <= 1
            score = (images[:, 0, 0, 0] - 0.5) * 8
            return torch.stack((torch.zeros_like(score), score), dim=1)

    def probe(model, pixels, seed):
        return probe_neighborhood(
            model, pixels, sigma=0.125, generator=torch.Generator().manual_seed(seed),
        )

    model = ToyClassifier().eval()
    fit_pixels = torch.tensor([0.1, 0.3, 0.7, 0.9]).reshape(-1, 1, 1, 1)
    fit_labels = torch.tensor([0, 0, 1, 1])
    validation = ValidationSplit("synthetic/train", (6, 15, 9, 18))
    seed_state = torch.random.get_rng_state()
    clean, clean_instability = probe(model, fit_pixels, seed=41)
    shifted, shifted_instability = probe(model, 1 - fit_pixels, seed=42)
    assert torch.equal(probe(model, fit_pixels, 41)[1], clean_instability)
    assert torch.equal(seed_state, torch.random.get_rng_state())
    assert (clean_instability > 0).any()

    fit = fit_calibrator(
        "ms_ts", validation=validation,
        clean=ValidationCache(
            validation.source_partition, "val", "clean", clean, fit_labels,
            torch.tensor(validation.indices), clean_instability,
        ),
        adversarial=ValidationCache(
            validation.source_partition, "val", "pgd10", shifted, fit_labels,
            torch.tensor(validation.indices), shifted_instability,
        ),
    )
    holdout_logits, holdout_instability = probe(
        model, torch.tensor([0.0, 0.5, 1.0]).reshape(-1, 1, 1, 1), seed=43,
    )
    holdout_calibrated = fit.transform(holdout_logits, holdout_instability)
    assert torch.equal(holdout_calibrated.argmax(1), holdout_logits.argmax(1))
    held_out_metrics = calibration_metrics(holdout_calibrated, torch.tensor([0, 1, 1]))
    assert held_out_metrics["accuracy"] == pytest.approx(2 / 3)
    assert held_out_metrics["aurc"] == pytest.approx(1 / 9)
    assert 0 <= abs(held_out_metrics["signed_gap"]) <= held_out_metrics["ece"] <= 1
    with pytest.raises(ValueError, match="eval mode"):
        probe(model.train(), fit_pixels, 44)
