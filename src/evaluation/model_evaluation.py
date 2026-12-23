"""Model evaluation metrics and comparison tables."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def regression_metrics(y_true, y_pred):
    """MAE, MSE, RMSE and R² for demand predictions."""

    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def positive_class_scores(model, X):
    """Score for the positive class: probability if available, else decision value."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classification_metrics(y_true, y_pred, y_score):
    """Accuracy, Precision, Recall, F1-score and ROC-AUC (positive class = 1)."""

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }


def confusion_table(y_true, y_pred, labels=("Normal Demand", "High Demand")):
    """Confusion matrix as a labelled DataFrame."""

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels],
    )


def roc_points(y_true, y_score, max_points=200):
    """ROC curve thinned to about ``max_points`` points (for saving/plotting)."""

    fpr, tpr, _ = roc_curve(y_true, y_score)
    keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
    return pd.DataFrame({"FPR": fpr[keep], "TPR": tpr[keep]})


def rank_models(results, metric, ascending):
    """Sort a list of result dicts (or a DataFrame) by ``metric``."""

    table = pd.DataFrame(results)
    return table.sort_values(metric, ascending=ascending).reset_index(drop=True)
