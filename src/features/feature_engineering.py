"""Feature engineering for regression, classification and the dashboard.

Reproduces notebook 04_feature_engineering.

Features
--------
* **Time features** from the session start: hour, day of month, month,
  weekday, weekend flag and time period (Night / Morning / Afternoon / Evening).
* **Completed-history features** for each user and each charger, using only
  sessions that had *finished* before the current session started (so no
  information from the future or from overlapping sessions leaks in):
  past session count, past average demand, past average duration, minutes
  since the last completed session, and past sessions per day.
* **Flags**: unknown user (UserID 0, whose history is not meaningful) and
  whether user / charger / charger-duration history is available.

Post-session columns (end time, duration, duration status) and identifiers are
never used as model inputs.

Model preparation
-----------------
* Chronological split: the first 80% of unique start timestamps are training
  data, the rest are test data.
* Missing values are imputed with the **training** median (numeric) or mode
  (categorical).
* Numeric features are standardised and ``Location`` / ``Time_Period`` are
  one-hot encoded with a ColumnTransformer fitted on the training data only.
"""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import config
from src.preprocessing.data_preprocessing import load_cleaned_data  # noqa: F401  (re-exported)

UNKNOWN_USER_ID = config.UNKNOWN_USER_ID
TARGET = "Demand"

# Model inputs, in the column order the saved preprocessor expects
MODEL_FEATURES = [
    "ChargerCompany",
    "Location",
    "ChargerType",
    "Start_Hour",
    "Start_Day",
    "Start_Month",
    "Start_Weekday",
    "Is_Weekend",
    "Time_Period",
    "User_Past_Session_Count",
    "User_Past_Avg_Demand",
    "Charger_Past_Session_Count",
    "Charger_Past_Avg_Demand",
    "Is_Unknown_User",
    "User_Time_Since_Last_Session",
    "Charger_Time_Since_Last_Session",
    "User_Past_Avg_Duration",
    "Charger_Past_Avg_Duration",
    "User_Past_Session_Frequency",
    "Charger_Past_Session_Frequency",
    "User_History_Available",
    "Charger_History_Available",
    "Charger_Past_Duration_Available",
]

CATEGORICAL_FEATURES = ["Location", "Time_Period"]
NUMERIC_FEATURES = [name for name in MODEL_FEATURES if name not in CATEGORICAL_FEATURES]

HISTORY_SUFFIXES = [
    "Past_Session_Count",
    "Past_Avg_Demand",
    "Past_Avg_Duration",
    "Time_Since_Last_Session",
    "Past_Session_Frequency",
]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def get_time_period(hour):
    if 0 <= hour <= 5:
        return "Night"
    if 6 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 16:
        return "Afternoon"
    return "Evening"


def add_time_features(data):
    """Add the calendar features used by the models and the dashboard."""

    data = data.copy()
    start = data["StartDatetime"]

    data["Start_Hour"] = start.dt.hour
    data["Start_Day"] = start.dt.day
    data["Start_Month"] = start.dt.month
    data["Start_Weekday"] = start.dt.day_of_week
    data["Is_Weekend"] = data["Start_Weekday"].isin([5, 6]).astype(int)
    data["Time_Period"] = data["Start_Hour"].apply(get_time_period)

    return data


def to_nanoseconds(values):
    """Integer nanoseconds for a datetime Series, whatever its stored resolution.

    pandas may store datetimes in microseconds (datetime64[us]); the minute and
    day divisors used below assume nanoseconds.
    """
    return values.astype("datetime64[ns]").astype("int64").to_numpy()


def _completed_history(history, current_start_ns):
    """History features for one entity at the given start times.

    ``history`` holds that entity's sessions. Only sessions with a valid end
    time that ended strictly before each start time are counted.
    """

    n = len(current_start_ns)
    features = {
        "Past_Session_Count": np.zeros(n, dtype=float),
        "Past_Avg_Demand": np.full(n, np.nan),
        "Past_Avg_Duration": np.full(n, np.nan),
        "Time_Since_Last_Session": np.full(n, np.nan),
        "Past_Session_Frequency": np.full(n, np.nan),
    }

    valid = history[
        history["StartDatetime"].notna()
        & history["EndDatetime"].notna()
        & (history["EndDatetime"] >= history["StartDatetime"])
    ]

    if valid.empty:
        return features

    end_ns = to_nanoseconds(valid["EndDatetime"])
    start_ns = to_nanoseconds(valid["StartDatetime"])
    demand = valid["Demand"].to_numpy(dtype=float)
    duration = valid["Elapsed_Duration_Minutes"].to_numpy(dtype=float)

    order = np.argsort(end_ns, kind="stable")
    end_ns, start_ns = end_ns[order], start_ns[order]
    demand, duration = demand[order], duration[order]

    cumulative_demand = np.cumsum(demand)
    valid_duration = np.isfinite(duration) & (duration >= 0)
    cumulative_duration = np.cumsum(np.where(valid_duration, duration, 0))
    cumulative_duration_count = np.cumsum(valid_duration.astype(int))
    earliest_start = np.minimum.accumulate(start_ns)

    positions = np.searchsorted(end_ns, current_start_ns, side="left")
    has_history = positions > 0

    if not has_history.any():
        return features

    last = positions[has_history] - 1
    count = positions[has_history].astype(float)

    features["Past_Session_Count"][has_history] = count
    features["Past_Avg_Demand"][has_history] = cumulative_demand[last] / count

    duration_count = cumulative_duration_count[last]
    with np.errstate(invalid="ignore", divide="ignore"):
        features["Past_Avg_Duration"][has_history] = np.where(
            duration_count > 0,
            cumulative_duration[last] / np.maximum(duration_count, 1),
            np.nan,
        )

    features["Time_Since_Last_Session"][has_history] = (
        current_start_ns[has_history] - end_ns[last]
    ) / 60_000_000_000

    elapsed_days = (
        current_start_ns[has_history] - earliest_start[last]
    ) / 86_400_000_000_000
    with np.errstate(invalid="ignore", divide="ignore"):
        features["Past_Session_Frequency"][has_history] = np.where(
            elapsed_days > 0, count / np.where(elapsed_days > 0, elapsed_days, 1), np.nan
        )

    return features


def add_history_features(data, entity_column, prefix):
    """Add completed-history features for every session of every entity."""

    data = data.copy()
    columns = {
        suffix: np.full(len(data), np.nan) for suffix in HISTORY_SUFFIXES
    }
    columns["Past_Session_Count"] = np.zeros(len(data))

    positions_by_entity = data.groupby(entity_column, sort=False).indices

    for _, row_positions in positions_by_entity.items():
        group = data.iloc[row_positions]
        current_start = to_nanoseconds(group["StartDatetime"])
        features = _completed_history(group, current_start)

        for suffix in HISTORY_SUFFIXES:
            columns[suffix][row_positions] = features[suffix]

    for suffix in HISTORY_SUFFIXES:
        data[f"{prefix}_{suffix}"] = columns[suffix]

    return data


def add_availability_flags(data):
    data = data.copy()
    data["User_History_Available"] = (data["User_Past_Session_Count"] > 0).astype(int)
    data["Charger_History_Available"] = (
        data["Charger_Past_Session_Count"] > 0
    ).astype(int)
    data["Charger_Past_Duration_Available"] = (
        data["Charger_Past_Avg_Duration"].notna()
    ).astype(int)
    return data


def build_feature_dataset(data):
    """Full feature table for every historical session (notebook 04 logic)."""

    data = add_time_features(data)
    data["Is_Unknown_User"] = (data["UserID"] == UNKNOWN_USER_ID).astype(int)

    # User history only for identified users; unknown users have none
    known = data["Is_Unknown_User"] == 0
    user_features = add_history_features(data[known], "UserID", "User")

    for suffix in HISTORY_SUFFIXES:
        column = f"User_{suffix}"
        data[column] = np.nan
        data.loc[known, column] = user_features[column].to_numpy()

    data.loc[~known, "User_Past_Session_Count"] = 0

    data = add_history_features(data, "ChargerID", "Charger")
    data = add_availability_flags(data)

    return data


def build_session_features(
    sessions,
    charger_id,
    user_id,
    start_datetime,
):
    """Model features for a hypothetical new session.

    History is taken from ``sessions`` (the cleaned dataset), counting only
    sessions completed before ``start_datetime``.
    """

    charger_sessions = sessions[sessions["ChargerID"] == charger_id]
    if charger_sessions.empty:
        raise ValueError(f"Charger {charger_id} not found in the data.")

    charger_info = charger_sessions.iloc[-1]
    start = pd.Timestamp(start_datetime)

    start_ns = to_nanoseconds(pd.Series([start]))

    row = {
        "StartDatetime": start,
        "ChargerCompany": int(charger_info["ChargerCompany"]),
        "Location": charger_info["Location"],
        "ChargerType": int(charger_info["ChargerType"]),
        "Is_Unknown_User": int(user_id == UNKNOWN_USER_ID),
    }

    charger_history = _completed_history(charger_sessions, start_ns)
    for suffix in HISTORY_SUFFIXES:
        row[f"Charger_{suffix}"] = charger_history[suffix][0]

    if user_id == UNKNOWN_USER_ID:
        row["User_Past_Session_Count"] = 0
        for suffix in HISTORY_SUFFIXES[1:]:
            row[f"User_{suffix}"] = np.nan
    else:
        user_sessions = sessions[sessions["UserID"] == user_id]
        user_history = _completed_history(user_sessions, start_ns)
        for suffix in HISTORY_SUFFIXES:
            row[f"User_{suffix}"] = user_history[suffix][0]

    frame = pd.DataFrame([row])
    frame = add_time_features(frame)
    frame = add_availability_flags(frame)

    return frame


def impute_features(features, imputation_values):
    """Fill missing values with the training medians/modes (notebook 04)."""

    features = features[MODEL_FEATURES].copy()
    for column, value in imputation_values.items():
        if column in features.columns:
            features[column] = features[column].fillna(value)
    return features


# ---------------------------------------------------------------------------
# Train / test preparation
# ---------------------------------------------------------------------------

def chronological_split(data, test_size=config.TEST_SIZE):
    """Split by time: sessions before the cutoff timestamp are training data.

    The cutoff is the timestamp at position ``(1 - test_size)`` of the sorted
    unique start times, so sessions sharing a start time stay together.
    Returns (train, test, cutoff).
    """

    ordered = data.sort_values(by="StartDatetime").copy()
    unique_timestamps = np.sort(ordered["StartDatetime"].dropna().unique())
    cutoff = unique_timestamps[int(len(unique_timestamps) * (1 - test_size))]

    train = ordered[ordered["StartDatetime"] < cutoff].copy()
    test = ordered[ordered["StartDatetime"] >= cutoff].copy()
    return train, test, pd.Timestamp(cutoff)


def compute_imputation_values(train_features):
    """Training medians for numeric features and modes for categorical ones."""

    values = {}
    for column in MODEL_FEATURES:
        if column in CATEGORICAL_FEATURES:
            values[column] = train_features[column].mode().iloc[0]
        else:
            values[column] = float(train_features[column].median())
    return values


def build_preprocessor():
    """StandardScaler for numeric features, one-hot encoding for categories."""

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def prepare_model_data(feature_data, test_size=config.TEST_SIZE):
    """Split, impute and preprocess the engineered feature table.

    Returns a dict with dense X_train / X_test matrices, targets, row indices
    of the original data, the fitted preprocessor, imputation values, feature
    names and the split cutoff.
    """

    train, test, cutoff = chronological_split(feature_data, test_size)

    imputation_values = compute_imputation_values(train[MODEL_FEATURES])
    X_train_raw = impute_features(train, imputation_values)
    X_test_raw = impute_features(test, imputation_values)

    preprocessor = build_preprocessor()
    X_train = to_dense(preprocessor.fit_transform(X_train_raw))
    X_test = to_dense(preprocessor.transform(X_test_raw))

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": train[TARGET].to_numpy(),
        "y_test": test[TARGET].to_numpy(),
        "train_index": train.index.to_numpy(),
        "test_index": test.index.to_numpy(),
        "preprocessor": preprocessor,
        "imputation_values": imputation_values,
        "feature_names": list(preprocessor.get_feature_names_out()),
        "cutoff": cutoff,
    }


def save_model_data(model_data):
    """Write the processed matrices, targets, indices, preprocessor and metadata."""

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.PREPROCESSOR_FILE.parent.mkdir(parents=True, exist_ok=True)

    save_npz(config.X_TRAIN_FILE, csr_matrix(model_data["X_train"]))
    save_npz(config.X_TEST_FILE, csr_matrix(model_data["X_test"]))
    np.save(config.Y_TRAIN_FILE, model_data["y_train"])
    np.save(config.Y_TEST_FILE, model_data["y_test"])
    np.save(config.TRAIN_INDICES_FILE, model_data["train_index"])
    np.save(config.TEST_INDICES_FILE, model_data["test_index"])

    joblib.dump(model_data["preprocessor"], config.PREPROCESSOR_FILE)

    with open(config.IMPUTATION_FILE, "w", encoding="utf-8") as file:
        json.dump(model_data["imputation_values"], file, indent=4)

    metadata = {
        "target": TARGET,
        "split_method": "Chronological",
        "split_cutoff": model_data["cutoff"].isoformat(),
        "train_records": int(len(model_data["y_train"])),
        "test_records": int(len(model_data["y_test"])),
        "original_features": MODEL_FEATURES,
        "processed_features": model_data["feature_names"],
        "processed_feature_count": len(model_data["feature_names"]),
    }
    with open(config.FEATURE_METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)
