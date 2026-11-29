"""ERM, PGD adversarial training, and TRADES for image classifiers."""

import math
from collections.abc import Mapping
from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from adv_platform.attacks.base import BaseAttack
from adv_platform.attacks.gradient import _input_gradient, _l2, _project
from adv_platform.defenses.base import BaseDefense, EpochMetrics
from adv_platform.defenses.ema import ModelEMA
from adv_platform.models.normalization import NormalizedModel


def trades_kl(
    logits_adv: Tensor, logits_clean: Tensor, *, reduction: Literal["batchmean", "sum"] = "batchmean"
) -> Tensor:
    """Compute KL(clean || adversarial) from floating-point [B, K] logits."""
    dtype = torch.promote_types(logits_adv.dtype, logits_clean.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    return F.kl_div(
        logits_adv.log_softmax(dim=1, dtype=dtype),
        logits_clean.log_softmax(dim=1, dtype=dtype),
        reduction=reduction,
        log_target=True,
    )


class Trainer(BaseDefense):
    """Optimize one configured defense and evaluate distinct validation data."""

    def __init__(
        self,
        model: NormalizedModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        config: Mapping[str, Any],
        *,
        validation_attack: BaseAttack | None = None,
        training_attack: BaseAttack | None = None,
    ) -> None:
        super().__init__(model, train_loader, val_loader, optimizer, scheduler, config)
        self.device = next(model.parameters()).device
        self.training = config["training"]
        self.method = self.training["method"]
        if self.method not in ("erm", "pgd_at", "trades"):
            raise ValueError("training.method must be erm, pgd_at, or trades")
        if self.method == "pgd_at" and training_attack is None:
            raise ValueError("PGD-AT requires a training attack")
        self.training_attack = training_attack
        self.validation_attack = validation_attack
        self.use_amp = bool(self.training.get("use_amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        self.clip_grad = self.training.get("clip_grad")
        if self.clip_grad is not None and self.clip_grad <= 0:
            raise ValueError("training.clip_grad must be positive")
        ema = self.training.get("ema", {})
        self.ema = (
            ModelEMA(model, float(ema.get("decay", 0.999)), ema.get("warmup", True))
            if ema.get("enabled", False) else None
        )
        if self.method == "trades":
            attack = self.training["attack"]
            self.norm = attack.get("norm", "Linf")
            if self.norm not in ("Linf", "L2"):
                raise ValueError("TRADES norm must be Linf or L2")
            self.eps = float(attack["eps"])
            self.alpha = float(attack["alpha"])
            self.steps = int(attack["steps"])
            self.beta = float(self.training["beta"])
            maximum = 1 if self.norm == "Linf" else math.inf
            if not (
                math.isfinite(self.eps) and 0 <= self.eps <= maximum
                and math.isfinite(self.alpha) and 0 < self.alpha <= maximum and self.steps >= 1
            ):
                raise ValueError("TRADES requires finite nonnegative eps, positive alpha and steps")
            if not 0 <= self.beta < float("inf"):
                raise ValueError("TRADES beta must be finite and nonnegative")

    def _trades_examples(self, images: Tensor) -> Tensor:
        """Maximize detached clean-to-perturbed KL in [0, 1] with [B,C,H,W] floats."""
        origin = images.detach()
        if self.eps == 0:
            return origin.clone()
        with BaseAttack.attack_context(self.model):
            with torch.no_grad():
                clean_logits = self.model(origin)
                perturbed = _project(origin, 0.001 * torch.randn_like(origin), self.eps, self.norm)
            for _ in range(self.steps):
                perturbed = perturbed.detach().requires_grad_(True)
                objective = trades_kl(self.model(perturbed), clean_logits, reduction="sum")
                gradient = _input_gradient(objective, perturbed)
                with torch.no_grad():
                    direction = (
                        gradient.sign() if self.norm == "Linf"
                        else gradient / _l2(gradient).clamp_min(1e-12)
                    )
                    perturbed = _project(
                        origin, perturbed - origin + self.alpha * direction, self.eps, self.norm,
                    )
        return perturbed.detach()

    def _pgd_examples(self, images: Tensor, labels: Tensor) -> Tensor:
        """Run the configured training probe in eval mode with AMP disabled."""
        if self.training_attack is None:
            raise RuntimeError("Missing PGD training probe")
        with (
            BaseAttack.attack_context(self.model),
            torch.autocast(device_type=self.device.type, enabled=False),
        ):
            return self.training_attack(self.model, images, labels).detach()

    def _train_batch(self, images: Tensor, labels: Tensor) -> tuple[float, int]:
        """Update one batch of float32 pixels and int64 labels."""
        self.optimizer.zero_grad(set_to_none=True)
        adversarial = None
        if self.method == "pgd_at":
            images = self._pgd_examples(images, labels)
        elif self.method == "trades":
            with torch.autocast(device_type=self.device.type, enabled=False):
                adversarial = self._trades_examples(images)

        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            logits = self.model(images)
            loss = F.cross_entropy(logits, labels)
            if adversarial is not None:
                loss = loss + self.beta * trades_kl(self.model(adversarial), logits)

        if self.scaler is None:
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite {self.method} training loss")
            loss.backward()
        else:
            self.scaler.scale(loss).backward()
            if self.clip_grad is not None:
                self.scaler.unscale_(self.optimizer)
        if self.clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
        updated = True
        if self.scaler is None:
            self.optimizer.step()
        else:
            previous_scale = self.scaler.get_scale() if self.ema is not None else None
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if previous_scale is not None:
                updated = self.scaler.get_scale() >= previous_scale
        if self.ema is not None and updated:
            self.ema.update(self.model)
        return loss.item(), (logits.detach().argmax(dim=1) == labels).sum().item()

    def _validate(self) -> tuple[float, float | None]:
        """Measure clean accuracy and optionally robust accuracy with a fixed probe seed."""
        clean_correct = robust_correct = total = 0
        cuda_devices = []
        if self.device.type == "cuda":
            index = self.device.index
            cuda_devices = [index if index is not None else torch.cuda.current_device()]
        validation_seed = int(self.config["seed"])
        validation_model = self.ema.module if self.ema is not None else self.model
        with torch.random.fork_rng(devices=cuda_devices), BaseAttack.attack_context(validation_model):
            torch.random.default_generator.manual_seed(validation_seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(validation_seed)
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                with torch.no_grad():
                    clean = validation_model(images).argmax(dim=1) == labels
                total += len(labels)
                clean_correct += clean.sum().item()
                if self.validation_attack is not None:
                    adversarial = self.validation_attack(validation_model, images, labels)
                    with torch.no_grad():
                        robust = (validation_model(adversarial).argmax(dim=1) == labels) & clean
                    robust_correct += robust.sum().item()
        if total == 0:
            raise ValueError("Validation loader is empty")
        robust_acc = robust_correct / total if self.validation_attack is not None else None
        return clean_correct / total, robust_acc

    def train_epoch(self, epoch: int) -> EpochMetrics:
        """Train one epoch, select on validation, and step an optional epoch scheduler."""
        self.model.train()
        loss_sum = 0.0
        correct = total = 0
        for images, labels in self.train_loader:
            batch_loss, batch_correct = self._train_batch(
                images.to(self.device), labels.to(self.device)
            )
            loss_sum += batch_loss * len(labels)
            correct += batch_correct
            total += len(labels)
        if total == 0:
            raise ValueError("Training loader is empty")
        clean_acc, robust_acc = self._validate()
        if self.scheduler is not None:
            self.scheduler.step()
        return {
            "train_loss": loss_sum / total,
            "train_acc": correct / total,
            "val_clean_acc": clean_acc,
            "val_robust_acc": robust_acc,
        }
