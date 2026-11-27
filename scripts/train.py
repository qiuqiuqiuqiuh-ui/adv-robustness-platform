"""Training CLI for the image robustness platform."""

from adv_platform.smoke import train_smoke
from adv_platform.utils.config import apply_cli_overrides, build_parser, load_config


def main() -> None:
    """Load the effective config and run the selected training entry point."""
    parser = build_parser("Train an image classifier")
    args = parser.parse_args()
    config = apply_cli_overrides(load_config(args.config), args)
    if not config.get("smoke"):
        parser.error("The full training entry point is implemented in stage 2B")
    train_smoke(config)


if __name__ == "__main__":
    main()
