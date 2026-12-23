"""Filtering, aggregation and prediction helpers used by the dashboard pages."""

import numpy as np
import pandas as pd

import utils as u


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def apply_filters(data, filters):
    """Return the sessions that match the sidebar filters."""

    mask = pd.Series(True, index=data.index)

    start_date, end_date = filters["date_range"]
    mask &= data["Start_Date"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))

    for column, key in [
        ("Location", "locations"),
        ("Charger_Type_Label", "charger_types"),
        ("Company_Label", "companies"),
        ("Time_Period", "time_periods"),
    ]:
        selected = filters.get(key)
        if selected:
            mask &= data[column].isin(selected)

    day_type = filters.get("day_type", "All days")
    if day_type == "Weekdays":
        mask &= data["Is_Weekend"] == 0
    elif day_type == "Weekends":
        mask &= data["Is_Weekend"] == 1

    return data[mask]


# ---------------------------------------------------------------------------
# KPIs and aggregations
# ---------------------------------------------------------------------------

def usage_kpis(data):
    if data.empty:
        return None

    days = max(data["Start_Date"].nunique(), 1)

    return {
        "sessions": len(data),
        "total_demand": data["Demand"].sum(),
        "avg_demand": data["Demand"].mean(),
        "median_demand": data["Demand"].median(),
        "avg_duration_hours": data["Duration_Hours"].mean(),
        "users": data.loc[data["UserID"] != u.UNKNOWN_USER_ID, "UserID"].nunique(),
        "chargers": data["ChargerID"].nunique(),
        "locations": data["Location"].nunique(),
        "sessions_per_day": len(data) / days,
        "high_demand_share": data["High_Demand"].mean() * 100,
        "unknown_user_share": (data["UserID"] == u.UNKNOWN_USER_ID).mean() * 100,
    }


def demand_by(data, column):
    """Sessions and demand statistics for each value of ``column``."""

    summary = (
        data.groupby(column, observed=True)
        .agg(
            Sessions=("Demand", "size"),
            Total_Demand=("Demand", "sum"),
            Avg_Demand=("Demand", "mean"),
            Median_Demand=("Demand", "median"),
            High_Demand_Share=("High_Demand", "mean"),
            Chargers=("ChargerID", "nunique"),
        )
        .reset_index()
    )
    summary["High_Demand_Share"] *= 100
    summary["Sessions_Per_Charger"] = summary["Sessions"] / summary["Chargers"]
    return summary


def demand_over_time(data, frequency):
    """Sessions and demand per day / week / month."""

    grouped = (
        data.set_index("StartDatetime")
        .resample(frequency)
        .agg(Sessions=("Demand", "size"), Total_Demand=("Demand", "sum"), Avg_Demand=("Demand", "mean"))
        .reset_index()
    )
    return grouped


def hour_weekday_matrix(data, value):
    """Weekday x hour table of session count or average demand."""

    if value == "Sessions":
        table = data.pivot_table(
            index="Start_Weekday", columns="Start_Hour", values="Demand", aggfunc="size"
        )
    else:
        table = data.pivot_table(
            index="Start_Weekday", columns="Start_Hour", values="Demand", aggfunc="mean"
        )

    table = table.reindex(index=range(7), columns=range(24))
    table.index = u.WEEKDAY_NAMES
    return table


def charger_utilisation(data):
    """Per-charger usage, used to spot busy and under-used chargers."""

    if data.empty:
        return pd.DataFrame()

    active_days = max(data["Start_Date"].nunique(), 1)

    table = (
        data.groupby(["ChargerID", "Location", "Charger_Type_Label", "Company_Label"], observed=True)
        .agg(
            Sessions=("Demand", "size"),
            Total_Demand=("Demand", "sum"),
            Avg_Demand=("Demand", "mean"),
            High_Demand_Share=("High_Demand", "mean"),
        )
        .reset_index()
        .sort_values("Total_Demand", ascending=False)
    )
    table["Sessions_Per_Day"] = table["Sessions"] / active_days
    table["High_Demand_Share"] *= 100
    return table


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def prepare_session(sessions, charger_id, user_id, start_datetime, imputation_values, preprocessor):
    """Raw features, imputed features and the processed matrix for one session."""

    raw = u.build_session_features(sessions, charger_id, user_id, start_datetime)
    imputed = u.impute_features(raw, imputation_values)
    processed = to_dense(preprocessor.transform(imputed))
    return raw, processed


def predict_session(models, processed):
    regressor = models["regressor"]
    classifier = models["classifier"]

    demand = float(regressor.predict(processed)[0])

    if hasattr(classifier, "predict_proba"):
        probability = float(classifier.predict_proba(processed)[0, 1])
    else:
        probability = None

    high_demand = int(classifier.predict(processed)[0])

    return {"demand": demand, "probability": probability, "high_demand": high_demand}


def explain_session(explainer, processed, task):
    """SHAP values for one processed row, as (values, base_value)."""

    if explainer is None:
        return None, None

    values = np.asarray(explainer.shap_values(processed))
    base = np.ravel(np.asarray(explainer.expected_value))

    if task == "classification":
        if values.ndim == 3:
            values = values[:, :, 1] if values.shape[-1] == 2 else values[1]
        base = base[-1]
    else:
        base = base[0]

    return values[0], float(base)


def session_history_summary(raw):
    """Readable table of the history used for a prediction (real units)."""

    row = raw.iloc[0]

    def fmt(value, pattern):
        return "No history" if pd.isna(value) else pattern.format(value)

    return pd.DataFrame(
        [
            ("Location", row["Location"]),
            ("Charger type", u.charger_type_label(row["ChargerType"])),
            ("Charger company", u.charger_company_label(row["ChargerCompany"])),
            ("Time period", row["Time_Period"]),
            ("Weekend", "Yes" if row["Is_Weekend"] else "No"),
            ("User past sessions", f"{int(row['User_Past_Session_Count']):,}"),
            ("User past avg demand", fmt(row["User_Past_Avg_Demand"], "{:.2f} kWh")),
            ("User past avg duration", fmt(row["User_Past_Avg_Duration"], "{:.0f} min")),
            ("Charger past sessions", f"{int(row['Charger_Past_Session_Count']):,}"),
            ("Charger past avg demand", fmt(row["Charger_Past_Avg_Demand"], "{:.2f} kWh")),
            ("Charger past avg duration", fmt(row["Charger_Past_Avg_Duration"], "{:.0f} min")),
        ],
        columns=["Input", "Value"],
    )


def top_shap_contributions(values, feature_names, processed_row, top_n=12):
    """Largest SHAP contributions for one session, with readable labels."""

    table = pd.DataFrame({
        "Feature": feature_names,
        "Label": [u.readable_feature_name(name) for name in feature_names],
        "SHAP": values,
        "Scaled_Value": processed_row,
    })

    # One-hot columns that are 0 contribute "not this category"; keep them,
    # but label them clearly
    is_category = table["Feature"].str.startswith("cat__")
    table.loc[is_category & (table["Scaled_Value"] == 0), "Label"] = (
        "not " + table.loc[is_category & (table["Scaled_Value"] == 0), "Label"]
    )

    table["Abs"] = table["SHAP"].abs()
    return table.sort_values("Abs", ascending=False).head(top_n).drop(columns="Abs")
