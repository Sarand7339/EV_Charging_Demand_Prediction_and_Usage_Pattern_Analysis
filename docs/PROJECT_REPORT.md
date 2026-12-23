# EV Charging Demand Prediction and Usage Pattern Analysis: Project Report

**Domain:** Electric Vehicles & Sustainable Transportation
**Data:** 72,843 EV charging sessions, 30 Sep 2021 – 30 Sep 2022
**Deliverables:** cleaned and processed data, 4 model families (regression, classification, forecasting, explainability), Streamlit dashboard

---

## 1. Summary

The project analyses one year of EV charging sessions and builds four components:

| Component | Question | Best model | Test performance |
|---|---|---|---|
| Regression | How much energy will this session draw? | LightGBM | RMSE 11.08 kWh, MAE 8.02 kWh, R² 0.365 |
| Classification | Will this be a high-demand session (≥ 14.2 kWh)? | Random Forest | F1 0.742, ROC-AUC 0.817, Accuracy 0.733 |
| Forecasting | How much energy will the network deliver per day? | Holt-Winters | 1-week-ahead MAPE 17.9%, 60-day MAPE 24.0% |
| Explainability | What drives demand? | Permutation importance, SHAP, LIME | All three agree on the top 3 drivers |

**Key findings**

1. **History predicts demand best.** A user's past average demand is the strongest predictor by a wide margin, followed by the charger's past average demand. Users and chargers are consistent over time.
2. **Time of day matters.** Evening (17:00–23:59) and night (00:00–05:59) sessions draw about 20–23 kWh on average, against 14–15 kWh for morning and afternoon. 43% of all sessions start in the evening; 18:00 is the busiest hour.
3. **Location differences are real but secondary.** Apartments and public areas deliver 40% of all energy. Camping, accommodation and bus-garage sites have the largest sessions (25–29 kWh) but few of them.
4. **Demand grew, then fell.** Daily demand roughly doubled from October 2021 to August 2022, then dropped about 25% in September 2022. Short-horizon forecasts refreshed weekly are reliable; long-horizon forecasts should be treated as scenarios.
5. **Single-session prediction is hard.** Even the best regressor explains about 36% of the variance. Session energy depends heavily on factors not in the data (battery level, vehicle, how long the driver stays). Classifying sessions as high/normal demand (73% accuracy) is more dependable than predicting exact kWh.

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | Charging Record: EV charging transaction dataset (CSV). The raw `ChargingRecords.csv` was supplied with the project brief and has no public download link |
| Processed data | Included in the repository in `data/processed/` (train/test matrices, targets, split indices, feature names, dashboard dataset) |
| Raw size | 72,856 rows × 13 columns |
| Period | 30 Sep 2021 17:14 – 30 Sep 2022 23:11 |
| Users | 2,336 identified users + unidentified sessions (`UserID` 0) |
| Chargers | 2,119 chargers in 14 location types, 2 companies, 2 charger types |
| Target | `Demand`: energy per session (treated as kWh; unit not documented) |

`ChargerCompany` and `ChargerType` are binary codes whose meaning is not documented; they are reported as "Company 0/1" and "Type 0/1".

---

## 3. Data Understanding and Cleaning

*Notebooks 01–02; code: `src/preprocessing/data_preprocessing.py`*

| Check | Result | Action |
|---|---|---|
| Missing values | 0 in every column | None needed |
| Blank or padded text | 0 | None needed |
| Exact duplicate rows | 13 | Removed (72,856 → 72,843 rows) |
| Timestamp validity | All start/end timestamps parse; 0 mismatches with the separate day/time columns | Converted to datetime |
| Time format | Some raw times are not zero-padded (`8:14:28`) | Standardised to `HH:MM:SS` on export |
| Demand | No missing, zero, negative or infinite values (min 0.01, max 97 kWh) | None needed |
| Identifier types | `UserID`, `ChargerID` are IDs, not quantities | Never used as numeric model inputs |

**Duration quality.** The recorded `Duration` did not always match the timestamps. A second-precision elapsed time was rebuilt from the day and time columns (`Elapsed_Duration_Minutes`). Rows were then labelled instead of dropped, because demand is still valid when the duration field is wrong:

| Duration_Status | Rule | Sessions |
|---|---|---|
| Acceptable_Difference | recorded vs elapsed within 1 minute | 69,364 (95.2%) |
| Minor_Discrepancy | 1–5 minutes | 1,298 (1.8%) |
| Major_Discrepancy | more than 5 minutes | 2,164 (3.0%) |
| Invalid_Timestamps | session ends before it starts | 17 (0.02%) |

Duration is only known after a session ends, so it is used for analysis but **never as a model input**.

**Outliers.** The IQR rule flags 3,441 demand values (4.7%) and 3,922 durations (5.4%) as outliers (notebook 03). They were **kept**: long, high-energy sessions are plausible (for example overnight charging), and removing them would bias the models towards short sessions.

---

## 4. Exploratory Data Analysis

*Notebook 03; dashboard pages Overview, Location & Charger and Time Trends*

### Overall usage

| Metric | Value |
|---|---|
| Total energy delivered | 1,270,576 kWh |
| Average / median session | 17.44 / 14.10 kWh |
| 95th percentile session | 46.2 kWh |
| Sessions from unidentified users | 43.3% |

The demand distribution is right-skewed: most sessions are small, with a long tail of large sessions.

### By location

| Location | Sessions | Avg kWh | Share of energy |
|---|---|---|---|
| apartment | 14,036 | 18.74 | 20.7% |
| public area | 14,076 | 17.90 | 19.8% |
| resort | 8,854 | 17.28 | 12.0% |
| hotel | 8,598 | 14.70 | 9.9% |
| company | 7,557 | 16.25 | 9.7% |
| public institution | 7,023 | 17.40 | 9.6% |
| public parking lot | 3,394 | 17.19 | 4.6% |
| market | 3,005 | 16.57 | 3.9% |
| camping | 1,630 | 25.53 | 3.3% |
| restaurant | 2,222 | 17.81 | 3.1% |
| sightseeing | 1,203 | 15.25 | 1.4% |
| golf | 1,029 | 16.72 | 1.4% |
| accommodation | 187 | 29.06 | 0.4% |
| bus garage | 29 | 28.59 | 0.1% |

Hotels have the smallest average sessions among the large locations. Sites where vehicles stay for a long time (camping, accommodation, bus garages) have the largest.

### By charger

| Group | Sessions | Avg kWh | Median kWh |
|---|---|---|---|
| Charger type 0 | 57,896 | 17.05 | 13.10 |
| Charger type 1 | 14,947 | 18.96 | 17.16 |
| Company 0 | 27,134 | 16.70 | 13.30 |
| Company 1 | 45,709 | 17.89 | 14.65 |

### By time

| Time period | Hours | Share of sessions | Avg kWh |
|---|---|---|---|
| Night | 00–05 | 3.4% | 23.11 |
| Morning | 06–11 | 25.0% | 15.29 |
| Afternoon | 12–16 | 28.7% | 14.25 |
| Evening | 17–23 | 43.0% | 20.38 |

- **Busiest hour:** 18:00 (6,509 sessions). **Largest sessions:** start at 23:00 (27.7 kWh on average). **Smallest:** start at 12:00 (13.4 kWh).
- **Weekdays vs weekends:** average session size is almost the same (17.39 vs 17.60 kWh), but there are fewer sessions at weekends. Sunday is the quietest day (8,990 sessions); Thursday and Friday are the busiest (about 11,000 each).
- **Growth:** monthly sessions rose from 3,930 (Oct 2021) to a peak of 8,083 (Aug 2022), then fell to 6,263 in September 2022.

### Correlations

Recorded `Duration` correlates with `Demand` (Pearson 0.656; elapsed duration 0.604): longer sessions deliver more energy. Duration is a post-session value, so it explains demand but cannot be used to predict it in advance.

---

## 5. Feature Engineering

*Notebook 04; code: `src/features/feature_engineering.py`*

### Features (23 raw → 39 after encoding)

| Group | Features |
|---|---|
| Charger and location | `ChargerCompany`, `ChargerType`, `Location` (one-hot, 14 values) |
| Time of session start | `Start_Hour`, `Start_Day`, `Start_Month`, `Start_Weekday`, `Is_Weekend`, `Time_Period` (one-hot: Night / Morning / Afternoon / Evening) |
| User history | past session count, past average demand, past average duration, minutes since last completed session, past sessions per day |
| Charger history | the same five features per charger |
| Flags | `Is_Unknown_User`, `User_History_Available`, `Charger_History_Available`, `Charger_Past_Duration_Available` |

### Preventing data leakage

- **Completed history only.** A session's history features count only sessions that had *ended* before it started, so overlapping sessions and future information are excluded.
- **Unknown users.** Sessions with `UserID` 0 come from many different people, so user history is set to "none" for them rather than pooled.
- **Excluded inputs:** end time, duration, duration status (only known afterwards) and the raw IDs.
- **Chronological split:** the first 80% of unique start times (to 29 Jul 2022 22:47) are training data (58,114 sessions); the rest are test data (14,729 sessions). Sessions sharing a start time stay together.
- **Training-only statistics:** missing values are filled with training medians (numeric) or modes (categorical). The scaler and one-hot encoder are fitted on training data only.

**Timestamp unit fix.** pandas stores these timestamps in microseconds, while the history code assumed nanoseconds. As a result, "minutes since last session" was 1,000× too small and "sessions per day" 1,000× too large. This was corrected; the median gap between a user's sessions is now a realistic 2,690 minutes (about 1.9 days). Because the features are standardised, the model inputs and results were unaffected.

---

## 6. Regression: Predicting Session Demand

*Notebook 05; code: `src/models/regression.py`*

Six regressors were trained on the 39 processed features and scored on the chronological test set. Hyperparameters were chosen in notebook 05 on a time-ordered validation split of the training data. For example, the decision tree's depth was tuned there: an unrestricted tree overfits (test R² −0.31), while depth 10 generalises (R² 0.30).

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **LightGBM** | **8.024** | **122.69** | **11.077** | **0.365** |
| Random Forest | 8.060 | 123.24 | 11.101 | 0.362 |
| Gradient Boosting | 8.290 | 126.36 | 11.241 | 0.346 |
| XGBoost | 8.332 | 126.52 | 11.248 | 0.345 |
| Linear Regression | 8.603 | 133.15 | 11.539 | 0.311 |
| Decision Tree (depth 10) | 8.396 | 134.49 | 11.597 | 0.304 |

*Units: kWh (MSE in kWh²).*

- The tree ensembles beat the linear baseline by about 0.5 kWh RMSE and 5 points of R².
- An R² of about 0.36 means much of the session-to-session variation is unexplained. The features describe *who* charges *where* and *when*, but not the battery state, vehicle or planned stay.
- A typical prediction is off by about 8 kWh (MAE), which is useful for planning in aggregate but not for exact per-session billing.

**Most important features (permutation importance, LightGBM):**

| Rank | Feature | RMSE increase when shuffled |
|---|---|---|
| 1 | User past average demand | +2.18 kWh |
| 2 | Charger past average demand | +0.57 kWh |
| 3 | Start hour | +0.54 kWh |
| 4 | User time since last session | +0.16 kWh |
| 5 | User past session count | +0.09 kWh |

---

## 7. Classification: High-Demand Sessions

*Notebook 06; code: `src/models/classification.py`*

**Target.** A session is **High Demand** if its demand is at least the training-set median of **14.2 kWh**, otherwise **Normal Demand**.

**Class balance.** The median split gives 29,077 high vs 29,037 normal training sessions, a ratio of **1.00 : 1** (test set 1.05 : 1). No resampling is required.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.734** | **0.703** | 0.785 | **0.742** | **0.817** |
| XGBoost | 0.732 | 0.700 | 0.785 | 0.740 | 0.815 |
| LightGBM | 0.732 | 0.702 | 0.783 | 0.740 | 0.815 |
| SVM (RBF)* | 0.714 | 0.691 | 0.748 | 0.718 | 0.786 |
| KNN (k = 15) | 0.709 | 0.683 | 0.752 | 0.716 | 0.781 |
| Decision Tree | 0.708 | 0.688 | 0.734 | 0.710 | 0.782 |
| Logistic Regression | 0.705 | 0.689 | 0.719 | 0.704 | 0.786 |

*SVM trained on a stratified sample of 15,000 sessions because RBF-kernel training time grows roughly with the square of the rows.*

The Random Forest finds 78.5% of high-demand sessions (recall); 70.3% of the sessions it flags are truly high demand (precision).

**Resampling check.** Even though it was not required, the three techniques were tested on the training data only, with the Random Forest:

| Technique | Training rows | F1-score | ROC-AUC |
|---|---|---|---|
| Original | 58,114 | 0.7417 | 0.8173 |
| Random Oversampling | 58,154 | 0.7422 | 0.8171 |
| SMOTE | 58,154 | 0.7402 | 0.8169 |
| ADASYN | – | skipped: no samples generated on balanced data | – |

The changes are negligible (≤ 0.002 F1), confirming that the original data should be used.

**Factors associated with high-demand sessions:** high past average demand of the user and the charger, evening and night start times, charger type 1, and longer past sessions. Users with many past sessions lean slightly towards normal demand.

---

## 8. Demand Forecasting

*Notebook 08; code: `src/models/forecasting.py`*

**Series.** Total demand per day, 365 full days (the partial first day is dropped). The ADF test shows the level series is non-stationary (p = 0.35) and its first difference is stationary (p < 0.001). After removing the trend, the autocorrelation peaks at lags 7, 14 and 21 (about 0.2), confirming a weekly cycle. With one year of data, yearly seasonality cannot be modelled.

**Models.** Seasonal Naive (repeat last week; baseline), Holt-Winters (damped additive trend, weekly seasonality), SARIMA (1,1,1)(1,0,1,7) and Prophet (trend + weekly seasonality).

**Evaluation.** Two complementary tests:

| Model | 60-day holdout MAPE | 60-day holdout R² | 1-week-ahead MAPE | 1-week-ahead R² |
|---|---|---|---|---|
| **Holt-Winters** | **24.0%** | **−0.17** | **17.9%** | **0.23** |
| SARIMA | 27.9% | −0.57 | 18.1% | 0.20 |
| Seasonal Naive | 26.6% | −0.68 | 24.3% | −0.58 |
| Prophet | 29.5% | −0.75 | 25.4% | −0.34 |

- **60-day holdout:** trained to 1 Aug 2022, forecasting 2 Aug – 30 Sep in one go. All R² values are negative because weekly demand fell from about 35,000 kWh in early August to about 27,000 kWh in September. No model trained on a year of growth could anticipate this, so all of them over-forecast.
- **Rolling 1-week-ahead backtest:** for each of the last 8 weeks, refit on all earlier data and forecast the next 7 days. This matches how an operator would use forecasts and is the main selection criterion.
- **Holt-Winters is best on both tests**, for both daily demand and daily session counts.

**30-day forecast (Oct 2022):** about 113,700 kWh (3,790 kWh/day, close to the last 30 days' 3,706 kWh/day) and about 6,650 sessions, with 80% intervals. Per location, apartments and public areas are forecast to grow about 5–6%. Company and resort sites are forecast to fall 5–8%, and hotels and public institutions 2–3%.

---

## 9. Model Explainability

*Notebooks 05 and 07; code: `src/explainability/model_explanation.py`*

| Method | How it works | Used for |
|---|---|---|
| Permutation importance | Score drop on test data when one feature is shuffled | Global ranking, model-agnostic |
| Built-in importance | How much each feature is used inside the trees | Global ranking |
| SHAP (TreeExplainer) | Exact additive contribution of each feature to each prediction | Global summary plots and per-session explanations |
| LIME | Weighted linear model fitted around one perturbed session, on raw features in real units | Readable per-session rules, e.g. "User past avg demand > 15.8 kWh → +8.7 kWh" |

**Findings**

1. All methods rank **user past average demand**, **charger past average demand** and **start hour** as the top three drivers for both models.
2. SHAP and LIME global rankings agree well: Spearman rank correlation 0.65 (regression) and 0.71 (classification). They differ only on weaker features.
3. LIME's top-5 features were identical across 5 random seeds, so its explanations are stable. Its local linear fit is modest, so its weights should be read as indicative; SHAP is used for exact attribution.
4. Location, company, weekday/weekend and calendar features add little once user and charger history are known.

---

## 10. Streamlit Dashboard

*`streamlit/app.py`; run with `streamlit run streamlit/app.py`*

| Page | Content |
|---|---|
| Overview | 8 usage KPIs, monthly demand, demand distribution with the high-demand threshold, demand by location and time of day |
| Location & Charger | Total / average demand, sessions and sessions per charger by location, type and company; location × type heatmap; busiest and least-used chargers |
| Time Trends | Daily / weekly / monthly series with the train/test split marked; weekday × hour heatmap; top 5 locations over time |
| Demand Prediction | Choose charger, user (or unknown user), date and time; history is computed as in training; predicted kWh with a SHAP or LIME explanation; test-set accuracy |
| High-Demand Prediction | Probability of high demand with explanation; confusion matrix and probability distribution on test sessions |
| Demand Forecast | 7–90-day forecast for any filtered selection with 80% intervals, weekday profile, CSV download and an on-demand backtest |
| Model Performance | Regression, classification and forecasting comparison tables and charts, ROC curves |
| Feature Importance | Permutation and built-in importance for both models; high vs normal session profiles |
| Explanations (SHAP & LIME) | SHAP global importance, summary and dependence plots; single-session SHAP and LIME |

Sidebar filters (date range, location, charger type, company, time of day, weekday/weekend) apply to the analysis pages, the test-set results and the forecast.

---

## 11. Business Recommendations

1. **Plan capacity around evenings.** 43% of sessions start between 17:00 and 23:59, and these are the largest sessions. Charger availability, staffing and maintenance windows should avoid 17:00–21:00, and grid capacity should be sized for evening peaks.
2. **Prioritise apartments and public areas for expansion.** Together they deliver 40% of all energy, and they are forecast to keep growing.
3. **Use user and charger history.** Returning users are predictable. Operators can use the classifier to anticipate high-demand sessions, for example to route them to higher-capacity chargers or to schedule load.
4. **Forecast weekly, not quarterly.** Refreshed one-week-ahead forecasts are accurate to about 18% per day. Longer horizons should be presented as scenarios, especially around seasonal changes such as the September drop.
5. **Improve data capture.** 43% of sessions have no user ID, and 3% have unreliable durations. Identifying more users and recording battery state of charge would improve prediction accuracy the most.

---

## 12. Limitations and Future Work

- **Undocumented fields:** the unit of `Demand` and the meaning of the charger type and company codes are not documented.
- **One year of data:** annual seasonality and holiday effects cannot be modelled; the September 2022 drop is unexplained.
- **Missing drivers:** battery level, vehicle model, tariff and planned dwell time are not in the data, which caps regression accuracy (R² ≈ 0.36).
- **Future work:** hyperparameter search with time-series cross-validation; quantile regression for prediction intervals; holiday calendars and weather data for forecasting; per-charger forecasts; monitoring for data drift.

---

## 13. Reproducibility

```bash
pip install -r requirements.txt
python main.py                   # clean → features → models → forecast (about 10–15 minutes)
streamlit run streamlit/app.py
```

- All random seeds are fixed (`RANDOM_STATE = 42` in `config/config.py`).
- The pipeline reproduces the notebook outputs exactly: the cleaned CSV is byte-identical, and the processed matrices, model comparisons and SHAP values match.
- Results tables are saved in `reports/model_comparison/`, `reports/forecasting/` and `reports/explainability/`.
