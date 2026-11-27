"""Command-line entry point: ``kelpie config.yaml`` or ``python -m kelpie config.yaml``."""

import argparse
import logging
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kelpie", description="Run the kelpie galaxy group finder from a YAML config.")
    parser.add_argument("config", help="Path to the YAML configuration file.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only log warnings and errors.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    from .kelpie import run_from_config

    cat = run_from_config(args.config)
    if getattr(cat, "s_tot", None) is not None:
        print(f"S-score: {cat.s_tot:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
