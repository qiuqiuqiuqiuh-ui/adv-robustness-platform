"""Build and execute the configured training and validation pipeline."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

from adv_platform.attacks import BaseAttack, build_attack
from adv_platform.data.cifar10 import build_cifar10_train_val_loaders
from adv_platform.defenses.trainers import Trainer
from adv_platform.models.resnet_cifar import build_model
from adv_platform.utils.checkpoint import Checkpoint, experiment_metadata
from adv_platform.utils.config import resolve_device
from adv_platform.utils.logging import JsonlLogger
from adv_platform.utils.resume import CheckpointManager
from adv_platform.utils.seed import capture_rng_state, seed_everything

AttackFactory = Callable[[dict[str, Any]], BaseAttack]


def run_training(config: dict[str, Any], attack_factory: AttackFactory | None = None) -> None:
    """Build a model, train and persist it using only train/validation data."""
    if attack_factory is None:
        attack_factory = build_attack
    if not config["model"].get("normalized", True):
        raise ValueError("Training requires a normalized model")

    seed = config["seed"]
    seed_everything(seed)
    device = resolve_device(config["device"])
    paths = config["paths"]
    train_loader, val_loader = build_cifar10_train_val_loaders(
        paths["data_dir"], seed=seed, **config["data"]
    )
    model = build_model(**config["model"]).to(device)
    options = dict(config["optimizer"])
    if options.pop("name", "sgd") != "sgd":
        raise ValueError("optimizer.name must be sgd")
    optimizer = SGD(model.parameters(), **options)
    training = config["training"]
    epochs = int(training["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    stop_after = training.get("stop_after_epoch")
    if stop_after is not None and (type(stop_after) is not int or not 1 <= stop_after <= epochs):
        raise ValueError("training.stop_after_epoch must be in [1, training.epochs]")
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

    method = training["method"]
    validation_attack = None
    if method != "erm" or training.get("validate_robust", False):
        evaluation = config.get("evaluation", {})
        validation_config = evaluation.get("validation_attack", {
            "name": "pgd", "eps": evaluation.get("eps", 8 / 255),
            "alpha": 2 / 255, "steps": 10, "norm": "Linf", "random_start": True,
        })
        if training.get("attack", {}).get("norm") == "L2" and validation_config.get("norm") != "L2":
            raise ValueError("L2 training requires an explicit L2 validation attack")
        validation_attack = attack_factory(validation_config)
    train_attack = attack_factory(training["attack"]) if method == "pgd_at" else None
    trainer = Trainer(
        model, train_loader, val_loader, optimizer, scheduler, config,
        validation_attack=validation_attack, training_attack=train_attack,
    )
    manager = CheckpointManager(paths["checkpoint_dir"])
    metadata = experiment_metadata(config, seed, device)
    logger = JsonlLogger(Path(paths["log_dir"]) / "train.jsonl")
    generators = {
        name: loader.generator
        for name, loader in (("train", train_loader), ("val", val_loader))
        if loader.generator is not None
    }
    restored = manager.restore(
        config["resume"], model, optimizer, scheduler, trainer.scaler, loader_generators=generators,
        ema=trainer.ema,
    )
    if stop_after is not None and stop_after <= restored.start_epoch:
        raise ValueError("training.stop_after_epoch must advance the completed checkpoint")
    best = restored.best_robust_acc
    manager.write_metadata(metadata)
    for epoch in range(restored.start_epoch, stop_after if stop_after is not None else epochs):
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
        export = None
        if trainer.ema is not None:
            ema_state = trainer.ema.state_dict()
            checkpoint["ema_state_dict"] = ema_state
            export = ema_state["module_state_dict"]
        best = manager.save_epoch(
            checkpoint,
            val_clean_acc=metrics["val_clean_acc"] if method == "erm" else None,
            val_robust_acc=metrics["val_robust_acc"] if method != "erm" else None,
            loader_generators=generators,
            export_model_state_dict=export,
        )
        logger.log("train_epoch", epoch=epoch, **metrics, best_robust_acc=best)
