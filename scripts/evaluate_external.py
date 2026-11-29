"""Evaluate a pinned external CIFAR-10 model using the project's shared test protocol."""

from adv_platform.evaluation.pipeline import run_external_evaluation
from adv_platform.utils.config import apply_cli_overrides, build_parser, load_config


def main() -> None:
    parser = build_parser(__doc__)
    parser.add_argument("--max-samples", type=int, help="Limit the number of test images")
    args = parser.parse_args()
    try:
        config = apply_cli_overrides(load_config(args.config), args)
        run_external_evaluation(config, max_samples=args.max_samples)
    except (ImportError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
