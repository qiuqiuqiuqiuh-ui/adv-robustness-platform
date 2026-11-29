"""Diagnostic checks for finite-sample robustness measurements."""

from adv_platform.evaluation.evaluator import Results
from adv_platform.evaluation.schema import EpsilonPoint, SanityCheckResult


def run_sanity_checks(
    results: Results,
    curve: list[EpsilonPoint],
    *,
    num_classes: int,
    tolerance: float = 0.005,
) -> dict[str, SanityCheckResult]:
    """Report observed inconsistencies without claiming a robustness guarantee."""
    if num_classes <= 0 or not 0 <= tolerance <= 1:
        raise ValueError("num_classes and tolerance must be valid")
    ordered = sorted(curve, key=lambda point: point["epsilon"])
    increase = max(
        (b["robust_acc"] - a["robust_acc"] for a, b in zip(ordered, ordered[1:])),
        default=0.0,
    )
    monotonic: SanityCheckResult = {
        "status": "PASS" if len(ordered) > 1 and increase <= tolerance else "WARN",
        "detail": (
            f"Largest adjacent increase: {max(0, increase):.4f}."
            if len(ordered) > 1 else "At least two epsilon values are required."
        ),
    }

    single_key = "fgm_l2" if "fgm_l2" in results.probes else "fgsm"
    single_name = "FGM-L2" if single_key == "fgm_l2" else "FGSM"
    single, pgd = (results.probes.get(name) for name in (single_key, "pgd20"))
    if single is not None and pgd is not None:
        gap = pgd["robust_accuracy"] - single["robust_accuracy"]
        iterative: SanityCheckResult = {
            "status": "WARN" if gap > tolerance else "PASS",
            "detail": f"PGD-20 robust accuracy minus {single_name}: {gap:.4f}.",
        }
    else:
        iterative = {"status": "WARN", "detail": "Comparable FGSM/PGD-20 results are missing."}

    large = results.probes.get("large_budget")
    guess = 1 / num_classes
    if large is None:
        large_check: SanityCheckResult = {
            "status": "WARN", "detail": "The large-budget diagnostic was not run."
        }
    else:
        accuracy = large["robust_accuracy"]
        large_check = {
            "status": "PASS" if accuracy <= guess + max(tolerance, 0.05) else "WARN",
            "detail": f"Large-budget accuracy {accuracy:.4f}, chance reference {guess:.4f}.",
        }
    invalid = [name for name, item in results.probes.items() if not item["bounds_valid"]]
    bounds: SanityCheckResult = {
        "status": "FAIL" if invalid else "PASS" if results.probes else "WARN",
        "detail": (
            f"Invalid pixels or distances: {', '.join(invalid)}."
            if invalid else "All observed perturbations met the checked bounds."
            if results.probes else "No perturbations were tested."
        ),
    }
    return {
        "epsilon_monotonicity": monotonic,
        "iterative_vs_single_step": iterative,
        "large_budget": large_check,
        "perturbation_bounds": bounds,
    }
