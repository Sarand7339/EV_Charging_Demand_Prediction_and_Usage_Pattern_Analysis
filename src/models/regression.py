"""Regression models for charging demand prediction (notebook 05).

Six models are trained on the preprocessed training data and compared on the
chronological test set with MAE, MSE, RMSE and R². The model with the lowest
test RMSE is selected.
"""

import time

from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from config import config
from src.evaluation.model_evaluation import rank_models, regression_metrics


def get_regression_models(random_state=config.RANDOM_STATE):
    """Untrained regression models with the settings used in notebook 05."""

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=10, min_samples_leaf=10, random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_leaf=5,
            random_state=random_state, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=3,
            min_samples_leaf=5, random_state=random_state,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1, objective="reg:squarederror",
            random_state=random_state, n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=7, num_leaves=20,
            min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1, random_state=random_state,
            n_jobs=-1, verbosity=-1,
        ),
    }


def train_and_compare(X_train, y_train, X_test, y_test, models=None, log=print):
    """Fit every model and score it on the test set.

    Returns
    -------
    comparison : DataFrame sorted by RMSE (best first).
    fitted : dict of fitted models by name.
    """

    models = models or get_regression_models()
    results, fitted = [], {}

    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        metrics = regression_metrics(y_test, model.predict(X_test))
        results.append({"Model": name, **metrics, "Training_Time_Seconds": time.time() - start})
        fitted[name] = model
        log(f"  {name:<20} RMSE={metrics['RMSE']:.3f}  R2={metrics['R2']:.3f}")

    return rank_models(results, "RMSE", ascending=True), fitted
