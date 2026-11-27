"""Build and execute the configured training and validation pipeline."""

from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

from adv_platform.attacks.base import BaseAttack
from adv_platform.data.cifar10 import build_cifar10_train_val_loaders
from adv_platform.defenses.trainers import Trainer
from adv_platform.models.resnet_cifar import build_model
from adv_platform.utils.checkpoint import Checkpoint, experiment_metadata, save_checkpoint
from adv_platform.utils.config import resolve_device
from adv_platform.utils.logging import JsonlLogger
from adv_platform.utils.seed import capture_rng_state, seed_everything

AttackFactory = Callable[[dict[str, Any]], BaseAttack]


def save_training_epoch(
    directory: Path, checkpoint: Checkpoint, val_robust_acc: float | None
) -> float | None:
    """Publish the Stage 1 checkpoint files and retain the highest validation score."""
    best = checkpoint["best_robust_acc"]
    if val_robust_acc is not None and (best is None or val_robust_acc > best):
        best = val_robust_acc
        checkpoint = {**checkpoint, "best_robust_acc": best}
        save_checkpoint(directory / "best_robust.pt", checkpoint)
    save_checkpoint(directory / "latest.pt", checkpoint)
    return best


def run_training(config: dict[str, Any], attack_factory: AttackFactory | None = None) -> None:
    """Build a model, train and persist it using only train/validation data."""
    if attack_factory is None:
        try:
            from adv_platform.attacks import build_attack
        except ImportError as exc:
            raise RuntimeError("Full validation requires the stage 2A attack factory") from exc
        attack_factory = build_attack

    seed = config["seed"]
    seed_everything(seed)
    device = resolve_device(config["device"])
    paths = config["paths"]
    train_loader, val_loader = build_cifar10_train_val_loaders(
        paths["data_dir"], seed=seed, **config["data"]
    )
    model = build_model(**config["model"]).to(device)
    if not config["model"].get("normalized", True):
        raise ValueError("Training requires a normalized model")
    options = dict(config["optimizer"])
    if options.pop("name", "sgd") != "sgd":
        raise ValueError("optimizer.name must be sgd")
    optimizer = SGD(model.parameters(), **options)
    training = config["training"]
    epochs = int(training["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    schedule = dict(config.get("scheduler", {}))
    schedule_name = schedule.pop("name", None)
    if schedule_name == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, **schedule)
    elif schedule_name == "multistep":
        scheduler = MultiStepLR(optimizer, **schedule)
    elif schedule_name is None:
        scheduler = None
    else:
        raise ValueError("scheduler.name must be cosine or multistep")

    val_attack_config = config.get("evaluation", {}).get("validation_attack", {
        "name": "pgd", "eps": config.get("evaluation", {}).get("eps", 8 / 255),
        "alpha": 2 / 255, "steps": 10, "norm": "Linf", "random_start": True,
    })
    train_attack = attack_factory(training["attack"]) if training["method"] == "pgd_at" else None
    trainer = Trainer(
        model, train_loader, val_loader, optimizer, scheduler, config,
        validation_attack=attack_factory(val_attack_config), training_attack=train_attack,
    )
    target = Path(paths["checkpoint_dir"])
    metadata = experiment_metadata(config, seed, device)
    logger = JsonlLogger(Path(paths["log_dir"]) / "train.jsonl")
    generators = {
        name: loader.generator
        for name, loader in (("train", train_loader), ("val", val_loader))
        if loader.generator is not None
    }
    manager = None
    start, best = 0, None
    if find_spec("adv_platform.utils.resume") is not None:
        from adv_platform.utils.resume import CheckpointManager

        manager = CheckpointManager(target)
        restored = manager.restore(
            config["resume"], model, optimizer, scheduler, trainer.scaler,
            loader_generators=generators,
        )
        start, best = restored.start_epoch, restored.best_robust_acc
        manager.write_metadata(metadata)
    elif config["resume"] is not None:
        raise RuntimeError("Full training resume requires the stage 2D checkpoint manager")
    for epoch in range(start, epochs):
        metrics = trainer.train_epoch(epoch)
        checkpoint: Checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": trainer.scaler.state_dict() if trainer.scaler is not None else None,
            "best_robust_acc": best,
            "rng_state": capture_rng_state(),
            "metadata": metadata,
        }
        val_score = metrics["val_robust_acc"]
        if manager is None:
            best = save_training_epoch(target, checkpoint, val_score)
        else:
            best = manager.save_epoch(
                checkpoint, val_robust_acc=val_score, loader_generators=generators,
            )
        logger.log("train_epoch", epoch=epoch, **metrics, best_robust_acc=best)
