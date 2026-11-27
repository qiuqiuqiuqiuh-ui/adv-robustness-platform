"""JSON-compatible evaluation report schema."""

from typing import Literal, TypedDict

from adv_platform.evaluation.evaluator import Metrics, ProbeMetrics
from adv_platform.utils.checkpoint import ExperimentMetadata


class EpsilonPoint(TypedDict):
    """One pixel-space epsilon and its measured accuracy."""

    epsilon: float
    robust_acc: float


class SanityCheckResult(TypedDict):
    """Auditable outcome of a robustness evaluation check."""

    status: Literal["PASS", "WARN", "FAIL"]
    detail: str


class _OptionalMetrics(TypedDict, total=False):
    clean_metrics: Metrics
    probe_metrics: dict[str, ProbeMetrics]


class EvaluationReport(_OptionalMetrics):
    """Per-run report of measured accuracies in [0, 1] and experiment metadata."""

    clean_acc: float
    robust_acc: dict[str, float]
    epsilon_curves: dict[str, list[EpsilonPoint]]
    sanity_checks: dict[str, SanityCheckResult]
    num_samples: int
    checkpoint: str
    metadata: ExperimentMetadata
