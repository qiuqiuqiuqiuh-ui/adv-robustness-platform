"""Training CLI for the image robustness platform."""

from adv_platform.defenses.training import run_training
from adv_platform.smoke import train_smoke
from adv_platform.utils.config import apply_cli_overrides, build_parser, load_config


def main() -> None:
    """Load the effective config and run the selected training entry point."""
    parser = build_parser("Train an image classifier")
    args = parser.parse_args()
    config = apply_cli_overrides(load_config(args.config), args)
    if config.get("smoke"):
        train_smoke(config)
    else:
        run_training(config)


if __name__ == "__main__":
    main()
