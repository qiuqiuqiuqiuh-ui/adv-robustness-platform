"""JSON-compatible evaluation report schema."""

from typing import Any, Literal, TypedDict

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


class _OptionalProvenance(TypedDict, total=False):
    model_id: str
    upstream_revision: str
    training_config: dict[str, Any]
    training_seed: int
    training_gpu_name: str | None
    training_git_dirty: bool | None
    training_torch_version: str | None
    training_cuda_version: str | None
    ema_weights_exported: bool


class EvaluationProvenance(_OptionalProvenance):
    """Versioned identity for a Stage B evaluation and the weights it consumed."""

    schema_version: Literal[1]
    dataset: Literal["cifar10"]
    split: Literal["test"]
    evaluation_commit: str | None
    training_commit: str | None
    checkpoint_sha256: str | None
    weights_source: Literal["local", "robustbench"]
    torchvision_version: str
    autoattack_revision: str | None


class _OptionalMetrics(TypedDict, total=False):
    clean_metrics: Metrics
    probe_metrics: dict[str, ProbeMetrics]
    provenance: EvaluationProvenance
    evaluation_resume: dict[str, Any]


class EvaluationReport(_OptionalMetrics):
    """Per-run report of measured accuracies in [0, 1] and experiment metadata."""

    clean_acc: float
    robust_acc: dict[str, float]
    epsilon_curves: dict[str, list[EpsilonPoint]]
    sanity_checks: dict[str, SanityCheckResult]
    num_samples: int
    checkpoint: str
    metadata: ExperimentMetadata
