"""Entry point for the EV charging demand pipeline.

Examples
--------
Run everything (about 10-15 minutes)::

    python main.py

Run selected steps::

    python main.py --steps clean features
    python main.py --steps models --skip-resampling
    python main.py --steps forecast

Steps: clean -> features -> models -> forecast. See ``src/pipeline.py``.
"""

import argparse

from src.pipeline import STEPS, run_pipeline


def parse_arguments():
    parser = argparse.ArgumentParser(description="EV charging demand prediction pipeline")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=STEPS,
        default=STEPS,
        help="pipeline steps to run (default: all, in order)",
    )
    parser.add_argument(
        "--skip-resampling",
        action="store_true",
        help="skip the Random Oversampling / SMOTE / ADASYN comparison",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    run_pipeline(arguments.steps, compare_resampling=not arguments.skip_resampling)


if __name__ == "__main__":
    main()
