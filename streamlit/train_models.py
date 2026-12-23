"""Build everything the dashboard reads, running only the steps still missing.

Run from the project root:

    python streamlit/train_models.py

On a fresh copy (only data/raw/ChargingRecords.csv present) this runs the full
pipeline - clean, features, models, forecast - in about 10-15 minutes. When the
cleaned and processed data already exist it runs only the ``models`` step
(about 6 minutes), plus ``forecast`` if the forecasting results are missing.

To rebuild everything from scratch instead, use ``python main.py``.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def steps_to_run():
    """Missing prerequisite steps, then ``models`` (always) and ``forecast`` if needed."""

    steps = []
    if not config.CLEANED_DATA_FILE.exists():
        steps.append("clean")
    if not config.X_TRAIN_FILE.exists():
        steps.append("features")
    steps.append("models")
    if not config.FORECAST_COMPARISON_FILE.exists():
        steps.append("forecast")
    return steps


if __name__ == "__main__":
    if not config.CLEANED_DATA_FILE.exists() and not config.RAW_DATA_FILE.exists():
        sys.exit(f"Raw data not found. Place ChargingRecords.csv at {config.RAW_DATA_FILE}")
    run_pipeline(steps_to_run())
