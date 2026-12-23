"""Classification models for high-demand session detection (notebook 06).

Target: a session is **High Demand** (1) when its demand is at least the
training-set median, otherwise **Normal Demand** (0). Using the training
median keeps test data out of the threshold.

Seven classifiers are compared with Accuracy, Precision, Recall, F1-score and
ROC-AUC; the model with the highest F1-score (ties broken by ROC-AUC) is
selected. Class balance is checked, and Random Oversampling, SMOTE and ADASYN
can be compared on the training data only.
"""

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import config
from src.evaluation.model_evaluation import (
    classification_metrics,
    positive_class_scores,
    roc_points,
)

CLASS_LABELS = {0: "Normal Demand", 1: "High Demand"}


def create_classification_target(y_train, y_test):
    """Binary targets from the training median. Returns (y_train, y_test, threshold)."""

    threshold = float(np.median(y_train))
    return (
        (np.asarray(y_train) >= threshold).astype(int),
        (np.asarray(y_test) >= threshold).astype(int),
        threshold,
    )


def class_distribution(target):
    """Count and percentage of each class."""

    counts = pd.Series(target).value_counts().sort_index()
    return pd.DataFrame({
        "Demand_Category": [CLASS_LABELS[label] for label in counts.index],
        "Count": counts.to_numpy(),
        "Percentage": counts.to_numpy() / len(target) * 100,
    })


def imbalance_ratio(target):
    """Majority count divided by minority count (1.0 = perfectly balanced)."""

    counts = pd.Series(target).value_counts()
    return counts.max() / counts.min()


def get_classification_models(random_state=config.RANDOM_STATE):
    """Untrained classifiers with the settings used in notebook 06."""

    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=10, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=5,
            random_state=random_state, n_jobs=-1,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=random_state, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=7, num_leaves=20,
            min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=random_state, n_jobs=-1,
            verbosity=-1,
        ),
    }


def train_and_compare(
    X_train,
    y_train,
    X_test,
    y_test,
    models=None,
    svm_sample_size=config.SVM_TRAINING_SAMPLE,
    random_state=config.RANDOM_STATE,
    log=print,
):
    """Fit every classifier and score it on the test set.

    The RBF SVM scales roughly quadratically with rows, so it is trained on a
    stratified sample of ``svm_sample_size`` training sessions.

    Returns
    -------
    comparison : DataFrame sorted by F1-score then ROC-AUC (best first).
    fitted : dict of fitted models by name.
    roc_curves : DataFrame of ROC points (Model, FPR, TPR).
    """

    models = models or get_classification_models(random_state)

    X_svm, y_svm = X_train, y_train
    if svm_sample_size and len(y_train) > svm_sample_size:
        X_svm, _, y_svm, _ = train_test_split(
            X_train, y_train, train_size=svm_sample_size,
            stratify=y_train, random_state=random_state,
        )

    results, fitted, curves = [], {}, []

    for name, model in models.items():
        start = time.time()
        if name == "SVM":
            model.fit(X_svm, y_svm)
        else:
            model.fit(X_train, y_train)

        scores = positive_class_scores(model, X_test)
        metrics = classification_metrics(y_test, model.predict(X_test), scores)
        results.append({"Model": name, **metrics, "Training_Time_Seconds": time.time() - start})
        fitted[name] = model
        curves.append(roc_points(y_test, scores).assign(Model=name))
        log(f"  {name:<20} F1={metrics['F1-score']:.3f}  ROC-AUC={metrics['ROC-AUC']:.3f}")

    comparison = (
        pd.DataFrame(results)
        .sort_values(["F1-score", "ROC-AUC"], ascending=False)
        .reset_index(drop=True)
    )
    roc_curves = pd.concat(curves, ignore_index=True)[["Model", "FPR", "TPR"]]
    return comparison, fitted, roc_curves


def compare_resampling(model, X_train, y_train, X_test, y_test, random_state=config.RANDOM_STATE, log=print):
    """Retrain ``model`` on oversampled training data and compare with the original.

    Only the training data is resampled; the test set is left untouched.
    A technique that cannot generate samples (for example ADASYN on already
    balanced data) is skipped with a message.
    """

    from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler

    resamplers = {
        "Random Oversampling": RandomOverSampler(random_state=random_state),
        "SMOTE": SMOTE(random_state=random_state),
        "ADASYN": ADASYN(random_state=random_state),
    }

    original = clone(model).fit(X_train, y_train)
    rows = [{
        "Technique": "Original (no resampling)",
        "Training_Rows": len(y_train),
        **classification_metrics(y_test, original.predict(X_test), positive_class_scores(original, X_test)),
    }]

    for name, resampler in resamplers.items():
        try:
            X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
        except (ValueError, RuntimeError) as error:
            log(f"  {name} skipped: {error}")
            continue

        resampled = clone(model).fit(X_resampled, y_resampled)
        rows.append({
            "Technique": name,
            "Training_Rows": len(y_resampled),
            **classification_metrics(y_test, resampled.predict(X_test), positive_class_scores(resampled, X_test)),
        })

    return pd.DataFrame(rows)
