import builtins
import io
import json
import random
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from torch import nn

from adv_platform.utils.checkpoint import Checkpoint, experiment_metadata, load_checkpoint
from adv_platform.utils.resume import CheckpointManager
from adv_platform.utils.seed import capture_rng_state, seed_everything


def _new_state():
    model = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.2), nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=2)
    generator = torch.Generator().manual_seed(37)
    return model, optimizer, scheduler, scaler, {"train": generator}


def _train(directory, epochs, resume=None):
    manager = CheckpointManager(directory)
    model, optimizer, scheduler, scaler, generators = _new_state()
    start = manager.restore(
        resume, model, optimizer, scheduler, scaler, loader_generators=generators
    )
    best = start.best_robust_acc
    metadata = experiment_metadata({"epochs": epochs}, 42, torch.device("cpu"))
    manager.write_metadata(metadata)
    for epoch in range(start.start_epoch, epochs):
        order = torch.randperm(4, generator=generators["train"])
        inputs = torch.rand(4, 4)[order] * (random.random() + np.random.rand())
        labels = torch.tensor([1, 0, 0, 1])[order]
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(inputs), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        state: Checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_robust_acc": best,
            "rng_state": capture_rng_state(),
            "metadata": metadata,
        }
        # Model selection must keep epoch 1 even as the training loss changes.
        best = manager.save_epoch(
            state, val_robust_acc=[0.2, 0.5, 0.3, 0.4][epoch],
            loader_generators=generators,
        )
    return start, load_checkpoint(manager.latest)


def test_full_resume_matches_four_uninterrupted_epochs(tmp_path: Path) -> None:
    seed_everything(42)
    _, baseline = _train(tmp_path / "baseline", 4)
    seed_everything(42)
    split_dir = tmp_path / "split"
    _train(split_dir, 2)
    seed_everything(99)
    start, resumed = _train(split_dir, 4, resume="auto")
    assert (start.start_epoch, start.best_robust_acc) == (2, 0.5)
    assert resumed["epoch"] == baseline["epoch"] == 3
    torch.testing.assert_close(resumed["model_state_dict"], baseline["model_state_dict"])
    torch.testing.assert_close(
        resumed["optimizer_state_dict"], baseline["optimizer_state_dict"], rtol=0, atol=0
    )
    assert resumed["scheduler_state_dict"] == baseline["scheduler_state_dict"]
    assert resumed["scaler_state_dict"] == baseline["scaler_state_dict"]
    torch.testing.assert_close(resumed["loader_rng_state"], baseline["loader_rng_state"])
    assert load_checkpoint(split_dir / "latest_prev.pt")["epoch"] == 2
    assert load_checkpoint(split_dir / "best_robust.pt")["epoch"] == 1
    metadata = json.loads((split_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["git_commit"] and isinstance(metadata["git_dirty"], bool)
    assert metadata["config"] == {"epochs": 4}
    assert metadata["torch_version"] == str(torch.__version__)
    assert metadata["cuda_version"] == torch.version.cuda


def test_auto_falls_back_and_keeps_previous_on_next_save(tmp_path: Path) -> None:
    seed_everything(42)
    _train(tmp_path, 2)
    manager = CheckpointManager(tmp_path)
    manager.latest.write_bytes(manager.latest.read_bytes()[:64])
    with pytest.warns(UserWarning, match="Ignoring unreadable"):
        candidate, state = manager.load("auto")
    assert candidate == manager.previous
    assert state["epoch"] == 0
    with pytest.warns(UserWarning, match="Preserving previous"):
        manager.save_epoch(state, val_robust_acc=0.1)
    assert load_checkpoint(manager.previous)["epoch"] == 0
    assert load_checkpoint(manager.latest)["epoch"] == 0
    assert load_checkpoint(manager.best)["epoch"] == 1


def test_auto_distinguishes_fresh_and_unrecoverable_runs(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path)
    assert manager.load("auto") is None
    manager.latest.write_bytes(b"not a checkpoint")
    with (
        pytest.warns(UserWarning, match="unreadable"),
        pytest.raises(RuntimeError, match="No valid checkpoint"),
    ):
        manager.load("auto")


def test_notebook_format_code_cells_and_no_literal_credentials() -> None:
    path = Path("notebooks/colab_runner.ipynb")
    raw = path.read_text(encoding="utf-8")
    notebook = json.loads(raw)
    assert notebook["nbformat"] == 4
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 7
    for cell in code:
        assert cell["execution_count"] is None and not cell["outputs"]
        compile("".join(cell["source"]), f"{path}:{cell['id']}", "exec")
    assert not re.search(r"(?:github_pat_|ghp_)[A-Za-z0-9_]{20,}", raw)
    assert "userdata.get" in raw and "GITHUB_TOKEN" in raw


@pytest.mark.parametrize("corruption", ["truncated_zip", "short_unreadable_content"])
def test_auto_falls_back_and_preserves_backup(tmp_path: Path, corruption: str) -> None:
    manager = CheckpointManager(tmp_path)
    manager.save_epoch(_checkpoint(0), val_robust_acc=0.7)
    manager.save_epoch(_checkpoint(1), val_robust_acc=0.8)
    broken = (manager.latest.read_bytes()[:64] if corruption == "truncated_zip"
              else b"truncated checkpoint")
    manager.latest.write_bytes(broken)

    with pytest.warns(UserWarning, match="Ignoring unreadable"):
        loaded = manager.load("auto")
    assert loaded is not None
    path, state = loaded
    assert path == manager.previous and state["epoch"] == 0

    with pytest.warns(UserWarning, match="Preserving previous"):
        score = manager.save_epoch(_checkpoint(1), val_robust_acc=0.6)
    assert score == 0.8
    assert load_checkpoint(manager.previous)["epoch"] == 0

    manager.latest.write_bytes(broken)
    manager.previous.write_bytes(broken)
    with pytest.warns(UserWarning, match="Ignoring unreadable") as warning_records:
        with pytest.raises(RuntimeError, match="No valid checkpoint"):
            manager.load("auto")
    assert len(warning_records) == 2


def _checkpoint(epoch: int, best_robust_acc: float | None = None) -> Checkpoint:
    return {
        "epoch": epoch,
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "scheduler_state_dict": None,
        "best_robust_acc": best_robust_acc,
        "rng_state": capture_rng_state(),
        "metadata": experiment_metadata({}, 42, torch.device("cpu")),
    }


def test_clean_and_robust_checkpoints_are_independent(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path)
    assert manager.save_epoch(_checkpoint(0), val_clean_acc=.4, val_robust_acc=.8) == .8
    assert manager.save_epoch(_checkpoint(1), val_clean_acc=.9, val_robust_acc=.7) == .8
    assert manager.save_epoch(_checkpoint(2), val_clean_acc=.9, val_robust_acc=.7) == .8
    clean = load_checkpoint(manager.best_clean)
    robust = load_checkpoint(manager.best)
    latest = load_checkpoint(manager.latest)
    assert clean["epoch"] == 1
    assert robust["epoch"] == 0
    assert latest["epoch"] == 2
    assert latest["best_clean_acc"] == .9 and latest["best_robust_acc"] == .8
    assert load_checkpoint(manager.previous)["epoch"] == 1


def test_erm_saves_only_best_clean(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path)
    assert manager.save_epoch(_checkpoint(0), val_clean_acc=.4) is None
    assert manager.save_epoch(_checkpoint(1), val_clean_acc=.9) is None
    assert load_checkpoint(manager.best_clean)["epoch"] == 1
    assert not manager.best.exists()


@pytest.mark.parametrize("damage", ["missing", "unreadable"])
def test_missing_or_unreadable_best_is_replaced(
    tmp_path: Path, damage: str
) -> None:
    manager = CheckpointManager(tmp_path)
    manager.save_epoch(_checkpoint(0), val_robust_acc=.8, val_clean_acc=.9)
    for path in (manager.best, manager.best_clean):
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"truncated checkpoint")

    if damage == "unreadable":
        with pytest.warns(UserWarning, match="Ignoring unreadable"):
            score = manager.save_epoch(_checkpoint(1, .8), val_robust_acc=.7, val_clean_acc=.8)
    else:
        score = manager.save_epoch(_checkpoint(1, .8), val_robust_acc=.7, val_clean_acc=.8)

    assert score == .7
    assert load_checkpoint(manager.best)["epoch"] == 1
    assert load_checkpoint(manager.best_clean)["epoch"] == 1
    assert load_checkpoint(manager.latest)["best_clean_acc"] == .8


def test_backup_reads_latest_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = CheckpointManager(tmp_path)
    manager.save_epoch(_checkpoint(0))
    reads = []

    def track_open(original):
        def tracked(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, Path)) and Path(file) == manager.latest and mode == "rb":
                reads.append(file)
            return original(file, mode, *args, **kwargs)
        return tracked

    with monkeypatch.context() as patches:
        patches.setattr(builtins, "open", track_open(builtins.open))
        patches.setattr(io, "open", track_open(io.open))
        manager.save_epoch(_checkpoint(1))
    assert len(reads) == 1
    assert load_checkpoint(manager.previous)["epoch"] == 0


@pytest.mark.parametrize(("smoke", "override", "limit", "expected"), [
    (False, "", None, []),
    (False, "", 1000, ["--max-samples", "1000"]),
    (False, "/content/weight.pt", 50,
     ["--resume", "/content/weight.pt", "--max-samples", "50"]),
    (True, "", None, ["--resume", "auto"]),
    (True, "/content/weight.pt", None, ["--resume", "/content/weight.pt"]),
])
def test_colab_evaluation_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: bool, override: str,
    limit: int | None, expected: list[str],
) -> None:
    path = Path("notebooks/colab_runner.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cell = next("".join(cell["source"]) for cell in notebook["cells"] if cell["id"] == "colab-7")
    display_module = ModuleType("IPython.display")
    display_module.Image = display_module.Markdown = display_module.display = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    requests = []
    scope = {
        "effective": {"smoke": smoke}, "EVAL_CHECKPOINT": override, "MAX_SAMPLES": limit,
        "RUN_MODE": "train_eval", "RECORD_PROVENANCE": False, "external": False,
        "report_dir": tmp_path, "checkpoint_dir": tmp_path, "cli_args": ["--config", "test.yaml"],
        "run_project": lambda *args: requests.append(list(args)),
    }
    exec(compile(cell, str(path), "exec"), scope)
    assert requests == [["scripts/evaluate.py", "--config", "test.yaml", *expected]]


def test_boolean_epoch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    state = _checkpoint(0)
    torch.save({**state, "epoch": True}, path)
    with pytest.raises(ValueError, match="invalid epoch"):
        load_checkpoint(path)
