"""Project-wide paths and settings.

Every module, the pipeline (``main.py``) and the Streamlit dashboard read their
file locations from here, so the folder layout is defined in one place.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CLASSIFICATION_DATA_DIR = PROCESSED_DATA_DIR / "classification"

RAW_DATA_FILE = RAW_DATA_DIR / "ChargingRecords.csv"
CLEANED_DATA_FILE = CLEANED_DATA_DIR / "cleaned_ChargingRecords.csv"

X_TRAIN_FILE = PROCESSED_DATA_DIR / "X_train.npz"
X_TEST_FILE = PROCESSED_DATA_DIR / "X_test.npz"
Y_TRAIN_FILE = PROCESSED_DATA_DIR / "y_train.npy"
Y_TEST_FILE = PROCESSED_DATA_DIR / "y_test.npy"
TRAIN_INDICES_FILE = PROCESSED_DATA_DIR / "train_indices.npy"
TEST_INDICES_FILE = PROCESSED_DATA_DIR / "test_indices.npy"
FEATURE_METADATA_FILE = PROCESSED_DATA_DIR / "feature_names.json"
DASHBOARD_DATA_FILE = PROCESSED_DATA_DIR / "dashboard_dataset.parquet"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

MODELS_DIR = ROOT_DIR / "models"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessing" / "preprocessor.joblib"
IMPUTATION_FILE = MODELS_DIR / "preprocessing" / "imputation_values.json"
REGRESSION_MODEL_FILE = MODELS_DIR / "regression" / "best_regression_model.joblib"
CLASSIFICATION_MODEL_FILE = MODELS_DIR / "classification" / "best_classification_model.joblib"
MODEL_METADATA_FILE = MODELS_DIR / "dashboard_metadata.json"

# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_COMPARISON_DIR = REPORTS_DIR / "model_comparison"
FORECASTING_REPORTS_DIR = REPORTS_DIR / "forecasting"
EXPLAINABILITY_REPORTS_DIR = REPORTS_DIR / "explainability"

REGRESSION_COMPARISON_FILE = MODEL_COMPARISON_DIR / "regression_model_comparison.csv"
CLASSIFICATION_COMPARISON_FILE = MODEL_COMPARISON_DIR / "classification_model_comparison.csv"
RESAMPLING_COMPARISON_FILE = MODEL_COMPARISON_DIR / "classification_resampling_comparison.csv"
REGRESSION_IMPORTANCE_FILE = MODEL_COMPARISON_DIR / "regression_feature_importance.csv"
CLASSIFICATION_IMPORTANCE_FILE = MODEL_COMPARISON_DIR / "classification_feature_importance.csv"
ROC_CURVES_FILE = MODEL_COMPARISON_DIR / "classification_roc_curves.csv"
SHAP_FILE = MODEL_COMPARISON_DIR / "shap_values.npz"
FORECAST_COMPARISON_FILE = FORECASTING_REPORTS_DIR / "forecast_model_comparison.csv"

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.2              # share of unique start timestamps in the test set
UNKNOWN_USER_ID = 0          # sessions without an identified user
SVM_TRAINING_SAMPLE = 15000  # RBF SVM is trained on a stratified sample
SHAP_SAMPLE_SIZE = 500
PERMUTATION_SAMPLE_SIZE = 4000
FORECAST_TEST_DAYS = 60
FORECAST_HORIZON_DAYS = 30
