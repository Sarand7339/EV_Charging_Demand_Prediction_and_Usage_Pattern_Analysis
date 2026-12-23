"""Time-series models for daily EV charging demand forecasting.

Used by ``notebooks/08_demand_forecasting.ipynb`` and the Streamlit dashboard.

The daily series (total kWh or number of sessions per day) has a rising trend
and a weekly cycle, and covers about one year, so models use weekly
seasonality only. Four models are compared on a chronological holdout:

* Seasonal naive - each day repeats the value from one week earlier (baseline)
* Holt-Winters   - exponential smoothing with additive trend and weekly season
* SARIMA         - seasonal ARIMA with a 7-day season
* Prophet        - additive trend + weekly seasonality (Meta's Prophet)
"""

import logging
import warnings

import numpy as np
import pandas as pd

SEASON_LENGTH = 7
DEFAULT_TEST_DAYS = 60
INTERVAL_WIDTH = 0.80

MODEL_NAMES = ["Seasonal Naive", "Holt-Winters", "SARIMA", "Prophet"]

# Prophet / cmdstanpy log every fit at INFO level
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Series preparation
# ---------------------------------------------------------------------------

def build_daily_series(sessions, measure="Demand", drop_partial_first_day=True):
    """Daily total demand (kWh) or daily session count.

    Parameters
    ----------
    sessions : DataFrame with ``StartDatetime`` and ``Demand`` columns.
    measure : "Demand" for total kWh per day, "Sessions" for sessions per day.
    drop_partial_first_day : the dataset starts late on its first day, so that
        day's total is not comparable with the others.
    """

    if measure not in ("Demand", "Sessions"):
        raise ValueError("measure must be 'Demand' or 'Sessions'")

    indexed = sessions.set_index("StartDatetime")["Demand"]
    resampled = indexed.resample("D")
    daily = resampled.sum() if measure == "Demand" else resampled.size()

    # Days without any session are genuine zeros
    daily = daily.asfreq("D", fill_value=0).astype(float)

    if drop_partial_first_day and len(daily) > 1:
        daily = daily.iloc[1:]

    daily.name = measure
    daily.index.name = "Date"
    return daily


def train_test_split_series(series, test_days=DEFAULT_TEST_DAYS):
    """Chronological split: the last ``test_days`` days are the holdout."""

    if len(series) <= test_days + 2 * SEASON_LENGTH:
        raise ValueError("Series is too short for the requested holdout.")
    return series.iloc[:-test_days], series.iloc[-test_days:]


# ---------------------------------------------------------------------------
# Models: each returns a DataFrame indexed by date with yhat, lower, upper
# ---------------------------------------------------------------------------

def _future_index(train, horizon):
    return pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")


def forecast_seasonal_naive(train, horizon):
    """Repeat the last observed week; interval from weekly-difference spread."""

    last_week = train.iloc[-SEASON_LENGTH:].to_numpy()
    yhat = np.resize(last_week, horizon)

    residuals = (train - train.shift(SEASON_LENGTH)).dropna()
    z = 1.2816  # 80% two-sided normal interval
    weeks_ahead = np.arange(horizon) // SEASON_LENGTH + 1
    spread = z * residuals.std() * np.sqrt(weeks_ahead)

    return pd.DataFrame(
        {"yhat": yhat, "lower": yhat - spread, "upper": yhat + spread},
        index=_future_index(train, horizon),
    )


def forecast_holt_winters(train, horizon):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            train,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=SEASON_LENGTH,
            initialization_method="estimated",
        ).fit()

    yhat = model.forecast(horizon).to_numpy()

    # Simple interval from in-sample residuals, widening with the horizon
    residual_std = np.std(train.to_numpy() - model.fittedvalues.to_numpy())
    spread = 1.2816 * residual_std * np.sqrt(1 + np.arange(horizon) / SEASON_LENGTH)

    return pd.DataFrame(
        {"yhat": yhat, "lower": yhat - spread, "upper": yhat + spread},
        index=_future_index(train, horizon),
    )


def forecast_sarima(train, horizon):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, SEASON_LENGTH),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)

    forecast = model.get_forecast(horizon)
    interval = forecast.conf_int(alpha=1 - INTERVAL_WIDTH)

    return pd.DataFrame(
        {
            "yhat": forecast.predicted_mean.to_numpy(),
            "lower": interval.iloc[:, 0].to_numpy(),
            "upper": interval.iloc[:, 1].to_numpy(),
        },
        index=_future_index(train, horizon),
    )


def forecast_prophet(train, horizon):
    from prophet import Prophet

    frame = pd.DataFrame({"ds": train.index, "y": train.to_numpy()})
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,  # only one year of data
        daily_seasonality=False,
        interval_width=INTERVAL_WIDTH,
    )
    model.fit(frame)

    future = pd.DataFrame({"ds": _future_index(train, horizon)})
    prediction = model.predict(future)

    return pd.DataFrame(
        {
            "yhat": prediction["yhat"].to_numpy(),
            "lower": prediction["yhat_lower"].to_numpy(),
            "upper": prediction["yhat_upper"].to_numpy(),
        },
        index=future["ds"].to_numpy(),
    )


FORECASTERS = {
    "Seasonal Naive": forecast_seasonal_naive,
    "Holt-Winters": forecast_holt_winters,
    "SARIMA": forecast_sarima,
    "Prophet": forecast_prophet,
}


def forecast(series, model_name, horizon):
    """Fit ``model_name`` on the whole series and forecast ``horizon`` days."""

    result = FORECASTERS[model_name](series, horizon)
    result.index = pd.DatetimeIndex(result.index, name="Date")
    # Demand and session counts cannot be negative
    return result.clip(lower=0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def forecast_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = actual - predicted

    nonzero = actual != 0
    mape = np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100 if nonzero.any() else np.nan
    total = np.sum((actual - actual.mean()) ** 2)

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "MAPE (%)": mape,
        "R2": 1 - np.sum(errors ** 2) / total if total > 0 else np.nan,
    }


def evaluate_models(series, test_days=DEFAULT_TEST_DAYS, model_names=None):
    """Fit every model on the training part and score it on the holdout.

    Returns
    -------
    metrics : DataFrame, one row per model, sorted by RMSE.
    forecasts : DataFrame of holdout forecasts (columns: Date, Model, Actual,
        yhat, lower, upper).
    """

    train, test = train_test_split_series(series, test_days)
    rows, frames = [], []

    for name in model_names or MODEL_NAMES:
        prediction = forecast(train, name, len(test))
        prediction.index = test.index

        rows.append({"Model": name, **forecast_metrics(test, prediction["yhat"])})

        frame = prediction.copy()
        frame.insert(0, "Actual", test.to_numpy())
        frame.insert(0, "Model", name)
        frames.append(frame.reset_index())

    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    forecasts = pd.concat(frames, ignore_index=True)
    return metrics, forecasts


def rolling_backtest(series, folds=8, horizon=SEASON_LENGTH, model_names=None):
    """Rolling-origin evaluation: refit each week and forecast the next week.

    This mirrors operational use (plan next week from all data so far) and is
    less sensitive to one trend break than a single long holdout.

    Returns
    -------
    metrics : DataFrame, one row per model (all folds pooled), sorted by RMSE.
    forecasts : DataFrame with Date, Model, Fold, Actual, yhat, lower, upper.
    """

    if len(series) <= folds * horizon + 4 * SEASON_LENGTH:
        raise ValueError("Series is too short for the requested backtest.")

    rows, frames = [], []

    for name in model_names or MODEL_NAMES:
        model_frames = []

        for fold in range(folds, 0, -1):
            cutoff = len(series) - fold * horizon
            train = series.iloc[:cutoff]
            test = series.iloc[cutoff:cutoff + horizon]

            prediction = forecast(train, name, len(test))
            prediction.index = test.index
            prediction.insert(0, "Actual", test.to_numpy())
            prediction.insert(0, "Fold", folds - fold + 1)
            prediction.insert(0, "Model", name)
            model_frames.append(prediction.reset_index())

        pooled = pd.concat(model_frames, ignore_index=True)
        rows.append({"Model": name, **forecast_metrics(pooled["Actual"], pooled["yhat"])})
        frames.append(pooled)

    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    forecasts = pd.concat(frames, ignore_index=True)
    return metrics, forecasts
