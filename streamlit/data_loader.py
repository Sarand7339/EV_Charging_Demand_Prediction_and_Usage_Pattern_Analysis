"""Cached loading of the dashboard's data, models and saved results.

Everything here is read from files produced by ``python main.py`` (or
``streamlit/train_models.py``, which runs the missing pipeline steps).
Streamlit caches each loader, so files are read once per session rather than
on every interaction.
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import utils as u

REQUIRED_FILES = [
    u.DASHBOARD_DATA_FILE,
    u.DASHBOARD_METADATA_FILE,
    u.REGRESSION_MODEL_FILE,
    u.CLASSIFICATION_MODEL_FILE,
    u.PREPROCESSOR_FILE,
    u.IMPUTATION_FILE,
    u.REGRESSION_COMPARISON_FILE,
    u.CLASSIFICATION_COMPARISON_FILE,
]


def missing_artifacts():
    """Files the dashboard needs that have not been created yet."""
    return [path for path in REQUIRED_FILES if not path.exists()]


@st.cache_data(show_spinner="Loading charging sessions ...")
def load_sessions():
    data = pd.read_parquet(u.DASHBOARD_DATA_FILE)
    data["StartDatetime"] = pd.to_datetime(data["StartDatetime"])
    data["EndDatetime"] = pd.to_datetime(data["EndDatetime"])

    # Readable dimension labels for charts and filters
    data["Charger_Type_Label"] = data["ChargerType"].map(u.charger_type_label)
    data["Company_Label"] = data["ChargerCompany"].map(u.charger_company_label)
    data["Start_Date"] = data["StartDatetime"].dt.normalize()
    data["Weekday_Name"] = data["Start_Weekday"].map(dict(enumerate(u.WEEKDAY_NAMES)))
    data["Demand_Category"] = np.where(data["High_Demand"] == 1, "High Demand", "Normal Demand")
    data["Duration_Hours"] = data["Elapsed_Duration_Minutes"].where(
        data["Elapsed_Duration_Minutes"] >= 0
    ) / 60

    return data


@st.cache_data
def load_metadata():
    with open(u.DASHBOARD_METADATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_imputation_values():
    with open(u.IMPUTATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource(show_spinner="Loading models ...")
def load_models():
    return {
        "preprocessor": joblib.load(u.PREPROCESSOR_FILE),
        "regressor": joblib.load(u.REGRESSION_MODEL_FILE),
        "classifier": joblib.load(u.CLASSIFICATION_MODEL_FILE),
    }


@st.cache_resource(show_spinner="Preparing SHAP explainers ...")
def load_explainers():
    import shap

    models = load_models()
    explainers = {}
    for task, key in [("regression", "regressor"), ("classification", "classifier")]:
        try:
            explainers[task] = shap.TreeExplainer(models[key])
        except Exception:
            explainers[task] = None
    return explainers


@st.cache_data
def load_csv(path):
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_shap():
    if not u.SHAP_FILE.exists():
        return None

    with np.load(u.SHAP_FILE, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


@st.cache_data
def processed_feature_names():
    return list(load_models()["preprocessor"].get_feature_names_out())


@st.cache_resource(show_spinner="Preparing LIME explainer ...")
def load_lime_explainer(task):
    """LIME explainer for "regression" or "classification" (raw-unit rules)."""

    from src.explainability.model_explanation import LimeSessionExplainer

    sessions = load_sessions()
    models = load_models()
    training_features = sessions.loc[sessions["Split"] == "Train", u.MODEL_FEATURES]

    return LimeSessionExplainer(
        training_features=training_features,
        feature_order=u.MODEL_FEATURES,
        preprocessor=models["preprocessor"],
        imputation_values=load_imputation_values(),
        model=models["regressor" if task == "regression" else "classifier"],
        mode=task,
    )
