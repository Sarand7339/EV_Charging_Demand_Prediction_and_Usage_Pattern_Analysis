"""Data loading, quality checks and cleaning (notebook 02_data_cleaning).

Cleaning steps
--------------
1. Check missing values and blank / padded text (none in this dataset).
2. Remove exact duplicate rows (13 in the raw file).
3. Parse the combined minute-precision timestamps and validate them against
   the separate day and time columns.
4. Rebuild second-precision start/end times from the day + time columns and
   compute ``Elapsed_Duration_Minutes``.
5. Compare the recorded ``Duration`` with the elapsed time and label each row
   with a ``Duration_Status`` instead of dropping rows:

   * ``Acceptable_Difference`` - within 1 minute
   * ``Minor_Discrepancy``     - 1 to 5 minutes
   * ``Major_Discrepancy``     - more than 5 minutes
   * ``Invalid_Timestamps``    - the session ends before it starts

6. Validate ``Demand`` (no missing, zero, negative or infinite values).
"""

import numpy as np
import pandas as pd

from config import config

DATETIME_FORMAT = "%Y-%m-%d %H:%M"
EXPORT_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

DURATION_STATUS_ORDER = [
    "Acceptable_Difference",
    "Minor_Discrepancy",
    "Major_Discrepancy",
    "Invalid_Timestamps",
]


def load_raw_data(path=config.RAW_DATA_FILE):
    """Read the raw charging records exactly as provided."""
    return pd.read_csv(path)


def data_quality_report(data):
    """Summary of missing values, blank text, duplicates and Demand validity."""

    text_columns = data.select_dtypes(include=["object", "string"]).columns
    blank_text = {
        column: int(data[column].astype(str).str.strip().eq("").sum())
        for column in text_columns
    }
    padded_text = {
        column: int((data[column] != data[column].astype(str).str.strip()).sum())
        for column in text_columns
    }

    report = {
        "rows": len(data),
        "columns": data.shape[1],
        "missing_values": int(data.isna().sum().sum()),
        "blank_text_values": int(sum(blank_text.values())),
        "padded_text_values": int(sum(padded_text.values())),
        "exact_duplicates": int(data.duplicated().sum()),
    }

    if "Demand" in data.columns:
        demand = pd.to_numeric(data["Demand"], errors="coerce")
        report.update({
            "demand_missing": int(demand.isna().sum()),
            "demand_zero": int((demand == 0).sum()),
            "demand_negative": int((demand < 0).sum()),
            "demand_infinite": int(np.isinf(demand).sum()),
        })

    return report


def remove_duplicates(data):
    """Drop exact duplicate rows, keeping the first occurrence."""

    cleaned = data.drop_duplicates(keep="first")
    return cleaned, len(data) - len(cleaned)


def parse_timestamps(data):
    """Parse the combined timestamps and check them against the day/time columns.

    Returns the data with ``StartDatetime`` / ``EndDatetime`` as datetimes and a
    dict of validation counts (all expected to be zero).
    """

    data = data.copy()
    data["StartDatetime"] = pd.to_datetime(data["StartDatetime"], format=DATETIME_FORMAT, errors="coerce")
    data["EndDatetime"] = pd.to_datetime(data["EndDatetime"], format=DATETIME_FORMAT, errors="coerce")

    rebuilt_start = pd.to_datetime(data["StartDay"] + " " + data["StartTime"], errors="coerce")
    rebuilt_end = pd.to_datetime(data["EndDay"] + " " + data["EndTime"], errors="coerce")

    checks = {
        "invalid_start": int(data["StartDatetime"].isna().sum()),
        "invalid_end": int(data["EndDatetime"].isna().sum()),
        "start_mismatches": int((rebuilt_start.dt.floor("min") != data["StartDatetime"]).sum()),
        "end_mismatches": int((rebuilt_end.dt.floor("min") != data["EndDatetime"]).sum()),
    }
    return data, checks


def elapsed_duration_minutes(data):
    """Second-precision session length from the separate day and time columns."""

    start = pd.to_datetime(data["StartDay"] + " " + data["StartTime"], format="%Y-%m-%d %H:%M:%S")
    end = pd.to_datetime(data["EndDay"] + " " + data["EndTime"], format="%Y-%m-%d %H:%M:%S")
    return (end - start).dt.total_seconds() / 60


def duration_status(recorded_duration, elapsed_minutes):
    """Label how well the recorded Duration matches the elapsed time."""

    difference = (recorded_duration - elapsed_minutes.round()).abs()

    return pd.Series(
        np.select(
            [elapsed_minutes < 0, difference <= 1, difference <= 5],
            ["Invalid_Timestamps", "Acceptable_Difference", "Minor_Discrepancy"],
            default="Major_Discrepancy",
        ),
        index=recorded_duration.index,
    )


def clean_dataset(raw_data):
    """Apply all cleaning steps.

    Returns
    -------
    cleaned : DataFrame with the original 13 columns plus
        ``Elapsed_Duration_Minutes`` and ``Duration_Status``.
    report : dict describing what was found and changed.
    """

    report = {"raw": data_quality_report(raw_data)}

    data, removed = remove_duplicates(raw_data)
    report["duplicates_removed"] = removed

    data, timestamp_checks = parse_timestamps(data)
    report["timestamp_checks"] = timestamp_checks

    cleaned = data[raw_data.columns.tolist()].copy()
    cleaned["Elapsed_Duration_Minutes"] = elapsed_duration_minutes(data)
    cleaned["Duration_Status"] = duration_status(data["Duration"], cleaned["Elapsed_Duration_Minutes"])

    report["duration_status"] = cleaned["Duration_Status"].value_counts().reindex(
        DURATION_STATUS_ORDER, fill_value=0
    ).to_dict()
    report["cleaned"] = data_quality_report(cleaned)

    return cleaned, report


def save_cleaned_data(cleaned, path=config.CLEANED_DATA_FILE):
    """Write the cleaned dataset with consistent date/time text formats."""

    export = cleaned.copy()

    # Raw times are not always zero-padded (e.g. "8:14:28"); write one format
    for column in ["StartDay", "EndDay"]:
        export[column] = pd.to_datetime(export[column], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    for column in ["StartTime", "EndTime"]:
        export[column] = pd.to_datetime(export[column], format="%H:%M:%S").dt.strftime("%H:%M:%S")

    for column in ["StartDatetime", "EndDatetime"]:
        export[column] = pd.to_datetime(export[column]).dt.strftime(EXPORT_DATETIME_FORMAT)

    path.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(path, index=False)
    return path


def load_cleaned_data(path=config.CLEANED_DATA_FILE):
    """Read the cleaned dataset with parsed timestamps."""

    data = pd.read_csv(path)
    data["StartDatetime"] = pd.to_datetime(data["StartDatetime"], errors="coerce")
    data["EndDatetime"] = pd.to_datetime(data["EndDatetime"], errors="coerce")
    return data
