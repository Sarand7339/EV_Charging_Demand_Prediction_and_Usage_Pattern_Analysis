"""End-to-end pipeline: raw data -> cleaning -> features -> models -> reports.

Steps (run in this order; see ``main.py`` for the command line):

``clean``     raw CSV -> data/cleaned/cleaned_ChargingRecords.csv
``features``  engineered features, chronological split, imputation and
              preprocessing -> data/processed/*, models/preprocessing/*
``models``    regression + classification comparison, best models, feature
              importance, SHAP values and the dashboard dataset
              -> models/*, reports/model_comparison/*, data/processed/dashboard_dataset.parquet
``forecast``  daily demand forecasting comparison and 30-day forecast
              -> reports/forecasting/*

The notebooks remain the place for exploration and narrative; this module is
the reproducible, scriptable version of the same workflow.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from config import config
from src.evaluation.model_evaluation import positive_class_scores
from src.explainability.model_explanation import importance_table, tree_shap_values
from src.features import feature_engineering as fe
from src.models import classification, forecasting, regression
from src.preprocessing import data_preprocessing as dp

STEPS = ["clean", "features", "models", "forecast"]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def run_cleaning():
    log("Cleaning raw data ...")
    cleaned, report = dp.clean_dataset(dp.load_raw_data())
    path = dp.save_cleaned_data(cleaned)
    log(f"  removed {report['duplicates_removed']} duplicates; "
        f"{report['cleaned']['rows']:,} sessions saved to {path.relative_to(config.ROOT_DIR)}")
    log(f"  duration status: {report['duration_status']}")
    return report


def run_feature_engineering(save=True):
    log("Engineering features ...")
    dataset = fe.build_feature_dataset(dp.load_cleaned_data())
    model_data = fe.prepare_model_data(dataset)

    if save:
        fe.save_model_data(model_data)
        log(f"  saved processed data: {len(model_data['y_train']):,} train / "
            f"{len(model_data['y_test']):,} test sessions, {len(model_data['feature_names'])} features")
    elif config.X_TRAIN_FILE.exists():
        # Models must be trained on the same features the notebooks used
        from scipy.sparse import load_npz

        saved = load_npz(config.X_TRAIN_FILE).toarray()
        if saved.shape != model_data["X_train"].shape or np.abs(saved - model_data["X_train"]).max() > 1e-6:
            raise RuntimeError(
                "Rebuilt features differ from data/processed/X_train.npz. "
                "Run the 'features' step (or notebook 04) first."
            )
        log("  rebuilt features match data/processed/X_train.npz")

    return dataset, model_data


def run_models(dataset, model_data, compare_resampling=True):
    X_train, X_test = model_data["X_train"], model_data["X_test"]
    y_train, y_test = model_data["y_train"], model_data["y_test"]
    feature_names = model_data["feature_names"]

    for directory in [config.REGRESSION_MODEL_FILE.parent, config.CLASSIFICATION_MODEL_FILE.parent,
                      config.MODEL_COMPARISON_DIR, config.CLASSIFICATION_DATA_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Regression ---------------------------------------------------------
    log("Training regression models ...")
    regression_comparison, regressors = regression.train_and_compare(X_train, y_train, X_test, y_test, log=log)
    best_regression = regression_comparison.loc[0, "Model"]
    regressor = regressors[best_regression]

    # Classification -----------------------------------------------------
    y_train_class, y_test_class, threshold = classification.create_classification_target(y_train, y_test)
    ratio = classification.imbalance_ratio(y_train_class)
    log(f"Training classification models (threshold {threshold} kWh, imbalance ratio {ratio:.2f}:1) ...")
    classification_comparison, classifiers, roc_curves = classification.train_and_compare(
        X_train, y_train_class, X_test, y_test_class, log=log
    )
    best_classification = classification_comparison.loc[0, "Model"]
    classifier = classifiers[best_classification]

    resampling = None
    if compare_resampling:
        log(f"Comparing resampling techniques with {best_classification} ...")
        resampling = classification.compare_resampling(
            classifiers[best_classification], X_train, y_train_class, X_test, y_test_class, log=log
        )

    # Explainability -----------------------------------------------------
    log("Calculating permutation importance ...")
    regression_importance = importance_table(
        regressor, X_test, y_test, feature_names, "neg_root_mean_squared_error",
        sample_size=config.PERMUTATION_SAMPLE_SIZE, random_state=config.RANDOM_STATE,
    )
    classification_importance = importance_table(
        classifier, X_test, y_test_class, feature_names, "roc_auc",
        sample_size=config.PERMUTATION_SAMPLE_SIZE, random_state=config.RANDOM_STATE,
    )

    log("Calculating SHAP values ...")
    rng = np.random.default_rng(config.RANDOM_STATE)
    # The first draw from this seed is the permutation-importance sample;
    # consume it so the SHAP sample is the second, independent draw
    rng.choice(len(X_test), min(config.PERMUTATION_SAMPLE_SIZE, len(X_test)), replace=False)
    shap_rows = np.sort(rng.choice(len(X_test), min(config.SHAP_SAMPLE_SIZE, len(X_test)), replace=False))
    shap_payload = {
        "feature_names": np.array(feature_names),
        "row_index": model_data["test_index"][shap_rows],
        "X": X_test[shap_rows],
    }
    for task, model in [("regression", regressor), ("classification", classifier)]:
        try:
            values, base = tree_shap_values(model, X_test[shap_rows], task)
            shap_payload[f"{task}_values"] = values
            shap_payload[f"{task}_base"] = np.array(base)
        except Exception as error:  # the best model may not be tree-based
            log(f"  SHAP skipped for {task}: {error}")

    # Save ---------------------------------------------------------------
    log("Saving models and reports ...")
    joblib.dump(regressor, config.REGRESSION_MODEL_FILE)
    joblib.dump(classifier, config.CLASSIFICATION_MODEL_FILE)

    np.save(config.CLASSIFICATION_DATA_DIR / "y_train_class.npy", y_train_class)
    np.save(config.CLASSIFICATION_DATA_DIR / "y_test_class.npy", y_test_class)
    with open(config.CLASSIFICATION_DATA_DIR / "classification_metadata.json", "w", encoding="utf-8") as file:
        json.dump({
            "target_name": "Demand_Category",
            "class_mapping": {"0": "Normal Demand", "1": "High Demand"},
            "threshold_method": "Training median",
            "demand_threshold": threshold,
        }, file, indent=4)

    regression_comparison.to_csv(config.REGRESSION_COMPARISON_FILE, index=False)
    classification_comparison.to_csv(config.CLASSIFICATION_COMPARISON_FILE, index=False)
    if resampling is not None:
        resampling.to_csv(config.RESAMPLING_COMPARISON_FILE, index=False)
    regression_importance.to_csv(config.REGRESSION_IMPORTANCE_FILE, index=False)
    classification_importance.to_csv(config.CLASSIFICATION_IMPORTANCE_FILE, index=False)
    roc_curves.to_csv(config.ROC_CURVES_FILE, index=False)
    np.savez_compressed(config.SHAP_FILE, **shap_payload)

    # Engineered dataset + test-set predictions for the dashboard
    test_index = model_data["test_index"]
    dataset = dataset.copy()
    dataset["Split"] = "Unused"
    dataset.loc[model_data["train_index"], "Split"] = "Train"
    dataset.loc[test_index, "Split"] = "Test"
    dataset["Predicted_Demand"] = np.nan
    dataset["High_Demand_Probability"] = np.nan
    dataset["Predicted_High_Demand"] = np.nan
    dataset.loc[test_index, "Predicted_Demand"] = regressor.predict(X_test)
    dataset.loc[test_index, "High_Demand_Probability"] = positive_class_scores(classifier, X_test)
    dataset.loc[test_index, "Predicted_High_Demand"] = classifier.predict(X_test)
    dataset["High_Demand"] = (dataset["Demand"] >= threshold).astype(int)
    dataset.to_parquet(config.DASHBOARD_DATA_FILE, index=True)

    metadata = {
        "best_regression_model": best_regression,
        "best_classification_model": best_classification,
        "classification_has_probability": bool(hasattr(classifier, "predict_proba")),
        "demand_threshold": threshold,
        "class_imbalance_ratio": float(ratio),
        "train_records": int(len(y_train)),
        "test_records": int(len(y_test)),
        "split_cutoff": str(model_data["cutoff"]),
        "svm_training_sample": config.SVM_TRAINING_SAMPLE,
        "shap_sample_size": int(len(shap_rows)),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(config.MODEL_METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    log(f"  best regression model: {best_regression} "
        f"(RMSE {regression_comparison.loc[0, 'RMSE']:.3f}, R2 {regression_comparison.loc[0, 'R2']:.3f})")
    best_scores = classification_comparison.loc[0]
    log(f"  best classification model: {best_classification} "
        f"(F1 {best_scores['F1-score']:.3f}, ROC-AUC {best_scores['ROC-AUC']:.3f})")
    return metadata


def run_forecasting():
    log("Forecasting daily demand ...")
    sessions = dp.load_cleaned_data()
    daily = forecasting.build_daily_series(sessions, measure="Demand")

    holdout, holdout_forecasts = forecasting.evaluate_models(daily, test_days=config.FORECAST_TEST_DAYS)
    backtest, backtest_forecasts = forecasting.rolling_backtest(daily, folds=8, horizon=7)

    columns = ["MAE", "RMSE", "MAPE (%)", "R2"]
    comparison = (
        holdout.set_index("Model")[columns].add_prefix("Holdout ")
        .join(backtest.set_index("Model")[columns].add_prefix("Backtest "))
        .sort_values("Backtest RMSE")
        .reset_index()
    )
    best = comparison.loc[0, "Model"]

    future = forecasting.forecast(daily, best, config.FORECAST_HORIZON_DAYS)
    future_sessions = forecasting.forecast(
        forecasting.build_daily_series(sessions, measure="Sessions"), best, config.FORECAST_HORIZON_DAYS
    )
    forecast_table = pd.DataFrame({
        "Forecast demand (kWh)": future["yhat"],
        "Lower 80%": future["lower"],
        "Upper 80%": future["upper"],
        "Forecast sessions": future_sessions["yhat"],
    })

    config.FORECASTING_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(config.FORECAST_COMPARISON_FILE, index=False)
    holdout_forecasts.to_csv(config.FORECASTING_REPORTS_DIR / "holdout_forecasts.csv", index=False)
    backtest_forecasts.to_csv(config.FORECASTING_REPORTS_DIR / "backtest_forecasts.csv", index=False)
    forecast_table.reset_index().to_csv(config.FORECASTING_REPORTS_DIR / "next_30_days_forecast.csv", index=False)

    best_row = comparison.loc[0]
    log(f"  best model: {best} (1-week-ahead MAPE {best_row['Backtest MAPE (%)']:.1f}%, "
        f"60-day holdout MAPE {best_row['Holdout MAPE (%)']:.1f}%)")
    log(f"  next {config.FORECAST_HORIZON_DAYS} days: {future['yhat'].sum():,.0f} kWh forecast")
    return comparison


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_pipeline(steps=None, compare_resampling=True):
    """Run the selected steps in order (all steps by default)."""

    steps = [step for step in STEPS if step in (steps or STEPS)]
    start = time.time()
    log(f"Running steps: {', '.join(steps)}")

    if "clean" in steps:
        run_cleaning()

    if "features" in steps or "models" in steps:
        dataset, model_data = run_feature_engineering(save="features" in steps)
        if "models" in steps:
            run_models(dataset, model_data, compare_resampling=compare_resampling)

    if "forecast" in steps:
        run_forecasting()

    log(f"Finished in {time.time() - start:.0f} seconds.")
