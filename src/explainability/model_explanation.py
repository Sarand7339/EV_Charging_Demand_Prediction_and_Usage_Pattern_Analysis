"""Model explainability: feature importance, SHAP and LIME.

* ``importance_table`` - permutation importance (test-set score drop when a
  feature is shuffled) plus the model's built-in importance.
* ``tree_shap_values`` - SHAP values for tree models (exact, additive).
* ``LimeSessionExplainer`` - LIME rules for one session in real units.

LIME explains one prediction by perturbing that session's features, asking the
model for predictions on the perturbed samples, and fitting a small weighted
linear model around the session. The result is a list of readable rules such
as ``User_Past_Avg_Demand > 17.30`` with a signed weight.

The explainer works on the *raw* model features (before scaling and one-hot
encoding) so the rules are in kWh, minutes and category names. A wrapper turns
LIME's numeric samples back into a DataFrame, imputes missing values with the
training medians, applies the saved preprocessor and calls the model.

Used by ``notebooks/07_model_explainability.ipynb`` and the dashboard.
"""

import numpy as np
import pandas as pd

# Features LIME should treat as categories rather than numbers
STRING_CATEGORICALS = ["Location", "Time_Period"]
BINARY_CATEGORICALS = [
    "ChargerCompany",
    "ChargerType",
    "Is_Weekend",
    "Is_Unknown_User",
    "User_History_Available",
    "Charger_History_Available",
    "Charger_Past_Duration_Available",
]

CLASS_NAMES = ["Normal Demand", "High Demand"]

# Readable labels for processed feature names (num__X / cat__Column_value)
FEATURE_LABELS = {
    "ChargerCompany": "Charger company",
    "ChargerType": "Charger type",
    "Start_Hour": "Start hour",
    "Start_Day": "Day of month",
    "Start_Month": "Month",
    "Start_Weekday": "Weekday",
    "Is_Weekend": "Weekend",
    "User_Past_Session_Count": "User past sessions",
    "User_Past_Avg_Demand": "User past avg demand",
    "Charger_Past_Session_Count": "Charger past sessions",
    "Charger_Past_Avg_Demand": "Charger past avg demand",
    "Is_Unknown_User": "Unknown user",
    "User_Time_Since_Last_Session": "User time since last session",
    "Charger_Time_Since_Last_Session": "Charger time since last session",
    "User_Past_Avg_Duration": "User past avg duration",
    "Charger_Past_Avg_Duration": "Charger past avg duration",
    "User_Past_Session_Frequency": "User session frequency",
    "Charger_Past_Session_Frequency": "Charger session frequency",
    "User_History_Available": "User history available",
    "Charger_History_Available": "Charger history available",
    "Charger_Past_Duration_Available": "Charger duration history available",
}


def readable_feature_name(processed_name):
    """'num__User_Past_Avg_Demand' -> 'User past avg demand', 'cat__Location_hotel' -> 'Location: hotel'."""

    if processed_name.startswith("num__"):
        raw = processed_name[len("num__"):]
        return FEATURE_LABELS.get(raw, raw.replace("_", " "))

    if processed_name.startswith("cat__"):
        raw = processed_name[len("cat__"):]
        for column, label in [("Location", "Location"), ("Time_Period", "Time period")]:
            if raw.startswith(column + "_"):
                return f"{label}: {raw[len(column) + 1:]}"
        return raw.replace("_", " ")

    return processed_name


def model_importance(model):
    """Built-in importance normalised to sum to 1 (absolute coefficients for linear models)."""

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
    else:
        return None

    total = values.sum()
    return values / total if total > 0 else values


def importance_table(model, X, y, feature_names, scoring, sample_size=None, n_repeats=5, random_state=42):
    """Permutation importance on (a sample of) the test set, plus built-in importance.

    ``scoring`` is a scikit-learn scorer name, e.g. "neg_root_mean_squared_error"
    for regression or "roc_auc" for classification.
    """

    from sklearn.inspection import permutation_importance

    rows = np.arange(len(X))
    if sample_size and len(X) > sample_size:
        rows = np.random.default_rng(random_state).choice(len(X), sample_size, replace=False)

    permutation = permutation_importance(
        model, X[rows], np.asarray(y)[rows], scoring=scoring,
        n_repeats=n_repeats, random_state=random_state, n_jobs=-1,
    )

    table = pd.DataFrame({
        "Feature": feature_names,
        "Label": [readable_feature_name(name) for name in feature_names],
        "Permutation_Mean": permutation.importances_mean,
        "Permutation_Std": permutation.importances_std,
    })

    built_in = model_importance(model)
    if built_in is not None:
        table["Model_Importance"] = built_in

    return table.sort_values("Permutation_Mean", ascending=False).reset_index(drop=True)


def tree_shap_values(model, X, task):
    """SHAP values and base value for a tree model.

    For classifiers, values are returned for the High Demand class only.
    Returns (values with shape [rows, features], base_value).
    """

    import shap

    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X))
    base_value = np.ravel(np.asarray(explainer.expected_value))

    if task == "classification":
        if values.ndim == 3:
            values = values[:, :, 1] if values.shape[-1] == 2 else values[1]
        return values, float(base_value[-1])

    return values, float(base_value[0])


def _to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


class LimeSessionExplainer:
    """LIME explainer for the regression or classification model.

    Parameters
    ----------
    training_features : DataFrame of raw model features (training sessions).
        Missing values are imputed before LIME learns feature distributions.
    feature_order : list of raw feature names in the preprocessor's input order.
    preprocessor : fitted ColumnTransformer saved by notebook 04.
    imputation_values : dict of training medians / modes per feature.
    model : fitted regressor or classifier.
    mode : "regression" or "classification".
    sample_size : number of training rows LIME uses for feature statistics.
    """

    def __init__(
        self,
        training_features,
        feature_order,
        preprocessor,
        imputation_values,
        model,
        mode,
        sample_size=5000,
        random_state=42,
    ):
        from lime.lime_tabular import LimeTabularExplainer

        if mode not in ("regression", "classification"):
            raise ValueError("mode must be 'regression' or 'classification'")

        self.feature_order = list(feature_order)
        self.preprocessor = preprocessor
        self.imputation_values = imputation_values
        self.model = model
        self.mode = mode
        self.random_state = random_state

        sample = self._impute(training_features[self.feature_order])
        if len(sample) > sample_size:
            sample = sample.sample(sample_size, random_state=random_state)

        # Integer codes for string categories (LIME needs a numeric matrix)
        self.category_values = {
            column: sorted(sample[column].astype(str).unique())
            for column in STRING_CATEGORICALS
        }

        categorical_names = {}
        for column in STRING_CATEGORICALS:
            categorical_names[self.feature_order.index(column)] = self.category_values[column]
        for column in BINARY_CATEGORICALS:
            categorical_names[self.feature_order.index(column)] = ["0", "1"]

        self.categorical_indices = sorted(categorical_names)

        self.explainer = LimeTabularExplainer(
            training_data=self._encode(sample),
            feature_names=self.feature_order,
            categorical_features=self.categorical_indices,
            categorical_names=categorical_names,
            class_names=CLASS_NAMES if mode == "classification" else None,
            mode=mode,
            discretize_continuous=True,
            discretizer="quartile",
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Encoding between DataFrames and LIME's numeric arrays
    # ------------------------------------------------------------------

    def _impute(self, frame):
        frame = frame.copy()
        for column, value in self.imputation_values.items():
            if column in frame.columns:
                frame[column] = frame[column].fillna(value)
        return frame

    def _encode(self, frame):
        encoded = frame[self.feature_order].copy()
        for column in STRING_CATEGORICALS:
            lookup = {value: code for code, value in enumerate(self.category_values[column])}
            encoded[column] = encoded[column].astype(str).map(lookup).fillna(0)
        return encoded.astype(float).to_numpy()

    def _decode(self, array):
        frame = pd.DataFrame(array, columns=self.feature_order)
        for column in STRING_CATEGORICALS:
            values = np.array(self.category_values[column])
            codes = frame[column].round().clip(0, len(values) - 1).astype(int)
            frame[column] = values[codes]
        for column in BINARY_CATEGORICALS:
            frame[column] = frame[column].round().astype(int)
        return frame

    def predict(self, array):
        """Prediction function LIME calls on perturbed samples."""

        processed = _to_dense(self.preprocessor.transform(self._impute(self._decode(array))))
        if self.mode == "classification":
            return self.model.predict_proba(processed)
        return self.model.predict(processed)

    # ------------------------------------------------------------------
    # Explanations
    # ------------------------------------------------------------------

    def explain(self, session_features, num_features=10, num_samples=3000):
        """Explain one session.

        Parameters
        ----------
        session_features : one-row DataFrame of raw model features.

        Returns
        -------
        dict with
            ``rules``      DataFrame of Rule and Weight, largest effect first
            ``prediction`` model output (kWh, or probability of High Demand)
            ``local_prediction`` LIME's linear approximation of that output
            ``intercept``  the local model's intercept
            ``score``      R² of the local model on the perturbed samples
            ``explanation`` the raw ``lime`` Explanation object
        """

        from sklearn.utils import check_random_state

        row = self._encode(self._impute(session_features[self.feature_order]))[0]

        # Re-seed so the same session always gets the same explanation
        self.explainer.random_state = check_random_state(self.random_state)

        explanation = self.explainer.explain_instance(
            row,
            self.predict,
            num_features=num_features,
            num_samples=num_samples,
            labels=(1,) if self.mode == "classification" else None,
        )

        label = 1 if self.mode == "classification" else 0
        if self.mode == "classification":
            rules = explanation.as_list(label=1)
            prediction = float(self.predict(row.reshape(1, -1))[0, 1])
            local_prediction = float(np.ravel(explanation.local_pred)[0])
            intercept = float(explanation.intercept[1])
        else:
            rules = explanation.as_list()
            prediction = float(self.predict(row.reshape(1, -1))[0])
            local_prediction = float(np.ravel(explanation.local_pred)[0])
            intercept = float(explanation.intercept[label])

        table = pd.DataFrame(rules, columns=["Rule", "Weight"])
        table["Rule"] = table["Rule"].map(self._readable_rule)
        table["Effect"] = np.where(
            table["Weight"] >= 0,
            "Raises prediction" if self.mode == "regression" else "Raises high-demand probability",
            "Lowers prediction" if self.mode == "regression" else "Lowers high-demand probability",
        )

        return {
            "rules": table,
            "prediction": prediction,
            "local_prediction": local_prediction,
            "intercept": intercept,
            "score": float(explanation.score),
            "explanation": explanation,
        }

    @staticmethod
    def _readable_rule(rule):
        return rule.replace("_", " ")
