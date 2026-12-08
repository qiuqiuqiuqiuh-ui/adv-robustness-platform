"""Evaluation CLI for the image robustness platform."""

from adv_platform.evaluation.pipeline import run_evaluation
from adv_platform.evaluation.resume import EvaluationPaused
from adv_platform.smoke import evaluate_smoke
from adv_platform.utils.config import apply_cli_overrides, build_parser, load_config


def main() -> None:
    """Load the effective config and run the selected evaluation entry point."""
    parser = build_parser("Evaluate an image classifier")
    parser.add_argument("--max-samples", type=int, help="Limit the number of test images")
    parser.add_argument("--record-provenance", action="store_true", help="Record Stage B weight identity")
    parser.add_argument("--evaluation-state", help="Persist and resume completed sequential batches")
    parser.add_argument("--max-batches", type=int, help="Pause after this many new complete batches")
    args = parser.parse_args()
    config = apply_cli_overrides(load_config(args.config), args)
    if args.record_provenance:
        config.setdefault("evaluation", {})["record_provenance"] = True
    if config.get("smoke"):
        evaluate_smoke(config)
    else:
        try:
            run_evaluation(config, max_samples=args.max_samples,
                           checkpoint_path=args.evaluation_state, max_batches=args.max_batches)
        except EvaluationPaused as paused:
            print(f"EVAL_PAUSED samples={paused.completed}/{paused.total} state={paused.path}",
                  flush=True)


if __name__ == "__main__":
    main()
