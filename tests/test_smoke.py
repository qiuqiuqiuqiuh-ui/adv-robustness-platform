import json
from pathlib import Path

from adv_platform.smoke import evaluate_smoke, train_smoke
from adv_platform.utils.checkpoint import load_checkpoint
from adv_platform.utils.config import apply_cli_overrides, build_parser, load_config


def test_smoke_train_evaluate_round_trip(tmp_path: Path) -> None:
    config_file = Path("configs/smoke_cpu.yaml")
    parser = build_parser("Smoke test")
    args = parser.parse_args([
        "--config", str(config_file),
        "--checkpoint-dir", str(tmp_path / "checkpoint with spaces"),
        "--log-dir", str(tmp_path / "logs"),
        "--report-dir", str(tmp_path / "reports"),
        "--seed", "73",
    ])
    config = apply_cli_overrides(load_config(args.config), args)
    checkpoint_file = train_smoke(config)
    checkpoint = load_checkpoint(checkpoint_file)
    assert checkpoint["epoch"] == 0
    assert checkpoint["metadata"]["seed"] == 73
    assert checkpoint["best_robust_acc"] is None

    report_file = evaluate_smoke(config)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert 0 <= report["clean_acc"] <= 1
    assert report["num_samples"] == 4
    assert report["robust_acc"] == {}
    assert report["checkpoint"] == str(checkpoint_file)
    for name, event in (("train", "smoke_train"), ("evaluate", "smoke_evaluate")):
        line = (tmp_path / "logs" / f"{name}.jsonl").read_text(encoding="utf-8")
        assert json.loads(line)["event"] == event
