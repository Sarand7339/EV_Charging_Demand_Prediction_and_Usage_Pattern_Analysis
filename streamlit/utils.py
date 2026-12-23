"""Dashboard helpers: paths, labels and the shared feature engineering.

File locations come from ``config/config.py`` and feature engineering from
``src/features/feature_engineering.py``, so the dashboard uses exactly the same
logic as the notebooks and the pipeline. Only display labels live here.
"""

import sys
from pathlib import Path

# Make the project root importable (for config/ and src/) when run by Streamlit
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(1, str(PROJECT_ROOT))

from config import config  # noqa: E402
from src.explainability.model_explanation import readable_feature_name  # noqa: E402,F401
from src.features.feature_engineering import (  # noqa: E402,F401
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    UNKNOWN_USER_ID,
    build_feature_dataset,
    build_session_features,
    impute_features,
    load_cleaned_data,
)

# ---------------------------------------------------------------------------
# Paths used by the dashboard
# ---------------------------------------------------------------------------

CLEANED_DATA_FILE = config.CLEANED_DATA_FILE
PROCESSED_DIR = config.PROCESSED_DATA_DIR
DASHBOARD_DATA_FILE = config.DASHBOARD_DATA_FILE

PREPROCESSOR_FILE = config.PREPROCESSOR_FILE
IMPUTATION_FILE = config.IMPUTATION_FILE
REGRESSION_MODEL_FILE = config.REGRESSION_MODEL_FILE
CLASSIFICATION_MODEL_FILE = config.CLASSIFICATION_MODEL_FILE
DASHBOARD_METADATA_FILE = config.MODEL_METADATA_FILE

REPORTS_DIR = config.MODEL_COMPARISON_DIR
REGRESSION_COMPARISON_FILE = config.REGRESSION_COMPARISON_FILE
CLASSIFICATION_COMPARISON_FILE = config.CLASSIFICATION_COMPARISON_FILE
RESAMPLING_COMPARISON_FILE = config.RESAMPLING_COMPARISON_FILE
REGRESSION_IMPORTANCE_FILE = config.REGRESSION_IMPORTANCE_FILE
CLASSIFICATION_IMPORTANCE_FILE = config.CLASSIFICATION_IMPORTANCE_FILE
ROC_CURVES_FILE = config.ROC_CURVES_FILE
SHAP_FILE = config.SHAP_FILE
FORECAST_COMPARISON_FILE = config.FORECAST_COMPARISON_FILE

# ---------------------------------------------------------------------------
# Display labels
# ---------------------------------------------------------------------------

WEEKDAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

TIME_PERIOD_ORDER = ["Night", "Morning", "Afternoon", "Evening"]


def charger_type_label(value):
    """ChargerType is stored as 0/1 with no documented meaning."""
    return f"Type {int(value)}"


def charger_company_label(value):
    """ChargerCompany is stored as 0/1 with no documented meaning."""
    return f"Company {int(value)}"
