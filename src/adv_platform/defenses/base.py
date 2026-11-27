"""Training method interface and epoch metrics."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, TypedDict

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from adv_platform.models.normalization import NormalizedModel


class EpochMetrics(TypedDict):
    """Aggregate epoch loss and validation/training accuracies in [0, 1]."""

    train_loss: float
    train_acc: float
    val_clean_acc: float
    val_robust_acc: float | None


class BaseDefense(ABC):
    """Common training state for classifiers and defense methods."""

    def __init__(
        self,
        model: NormalizedModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        config: Mapping[str, Any],
    ) -> None:
        """Store the model, disjoint loaders, optimization state, and experiment config."""
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config

    @abstractmethod
    def train_epoch(self, epoch: int) -> EpochMetrics:
        """Train and validate one zero-based epoch. Return a fresh metrics dictionary."""
        raise NotImplementedError
