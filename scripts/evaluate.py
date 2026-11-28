"""Evaluation CLI for the image robustness platform."""

from adv_platform.evaluation.pipeline import run_evaluation
from adv_platform.smoke import evaluate_smoke
from adv_platform.utils.config import apply_cli_overrides, build_parser, load_config


def main() -> None:
    """Load the effective config and run the selected evaluation entry point."""
    parser = build_parser("Evaluate an image classifier")
    parser.add_argument("--max-samples", type=int, help="Limit the number of test images")
    args = parser.parse_args()
    config = apply_cli_overrides(load_config(args.config), args)
    if config.get("smoke"):
        evaluate_smoke(config)
    else:
        run_evaluation(config, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
