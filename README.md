# EV Charging Demand Prediction and Usage Pattern Analysis

An end-to-end machine learning project on **72,843 EV charging sessions** (Oct 2021 – Sep 2022). It analyses how charging demand varies by location, charger and time, and then:

- **predicts the energy demand** of a session before it starts (regression),
- **flags high-demand sessions** (classification),
- **forecasts daily demand** up to 90 days ahead (time series),
- **explains the predictions** with feature importance, SHAP and LIME,
- presents everything in an **interactive Streamlit dashboard**.

Workflow: **Data Understanding → Data Cleaning → EDA → Feature Engineering → Regression → Classification → Forecasting → Model Explainability → Streamlit Dashboard**

Full write-up: [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)

---

## Results at a glance

All models are evaluated on a **chronological test set** (the last 20% of start times, 29 Jul – 30 Sep 2022) that the models never see during training.

| Task | Best model | Test results |
|---|---|---|
| Regression: session demand (kWh) | LightGBM | RMSE 11.08 · MAE 8.02 · R² 0.365 (6 models compared) |
| Classification: High vs Normal demand | Random Forest | F1 0.742 · ROC-AUC 0.817 · Accuracy 0.733 (7 models compared) |
| Forecasting: daily demand | Holt-Winters | 1-week-ahead MAPE 17.9% · 60-day holdout MAPE 24.0% (4 models compared) |

**Main drivers of demand** (agreed by permutation importance, SHAP and LIME): the user's past average demand, the charger's past average demand, and the start hour. Evening and night sessions draw the most energy.

---

## Dataset

**Charging Record**: an EV charging transaction dataset (CSV, 72,856 rows, 13 columns). The raw file `ChargingRecords.csv` was supplied with the project brief and has no public download link. The processed dataset is included in this repository in `data/processed/`.

| Column | Description |
|---|---|
| `UserID`, `ChargerID` | Anonymised user and charger identifiers (`UserID` 0 = unidentified user) |
| `ChargerCompany`, `ChargerType` | Binary codes (0/1); their meaning is not documented |
| `Location` | One of 14 location types (apartment, public area, resort, hotel, …) |
| `StartDay`, `StartTime`, `EndDay`, `EndTime` | Session start and end, as text |
| `StartDatetime`, `EndDatetime` | Combined timestamps (minute precision) |
| `Duration` | Recorded session length (minutes) |
| `Demand` | **Target**: energy delivered per session (treated as kWh) |

**Included in the repository:** the processed dataset in `data/processed/`:
- the train/test feature matrices, targets and split indices;
- the feature names;
- `dashboard_dataset.parquet`, the engineered sessions with test-set predictions.

**Not included:** the raw and cleaned data (`data/raw/`, `data/cleaned/`) and the trained models (`*.joblib`). See `.gitignore`.

**To rebuild everything:** place the raw file at `data/raw/ChargingRecords.csv` and run `python main.py`.

---

## Project structure

```
├── config/config.py           # all paths and settings in one place
├── data/
│   ├── raw/                   # ChargingRecords.csv (input)
│   ├── cleaned/               # cleaned_ChargingRecords.csv
│   └── processed/             # train/test matrices, targets, feature metadata, dashboard dataset
├── docs/PROJECT_REPORT.md     # project documentation
├── models/                    # preprocessor, best regression and classification models
├── notebooks/                 # step-by-step analysis (see table below)
├── reports/
│   ├── model_comparison/      # regression/classification comparisons, importance, ROC, SHAP
│   ├── forecasting/           # forecast comparison and 30-day forecast
│   └── explainability/        # SHAP vs LIME results
├── src/
│   ├── preprocessing/data_preprocessing.py   # loading, quality checks, cleaning
│   ├── features/feature_engineering.py       # time + history features, split, preprocessing
│   ├── models/regression.py                  # regression models and comparison
│   ├── models/classification.py              # target, classifiers, imbalance handling
│   ├── models/forecasting.py                 # daily series, 4 forecasting models, backtests
│   ├── evaluation/model_evaluation.py        # metrics
│   ├── explainability/model_explanation.py   # permutation importance, SHAP, LIME
│   └── pipeline.py                           # end-to-end pipeline
├── streamlit/
│   ├── app.py                 # dashboard (9 pages)
│   ├── analytics.py           # filters, KPIs, aggregations, prediction helpers
│   ├── data_loader.py         # cached loading of data, models and saved results
│   ├── utils.py               # dashboard labels and shared imports
│   └── train_models.py        # builds only the pipeline steps whose outputs are missing
├── main.py                    # pipeline entry point
└── requirements.txt
```

### Notebooks

| Notebook | Content |
|---|---|
| `01_data_understanding` | Structure, data types, value ranges, first quality observations |
| `02_data_cleaning` | Missing values, duplicates, timestamp validation, duration quality labels |
| `03_exploratory_data_analysis` | Demand by location, charger, company and time; outliers (IQR); correlations |
| `04_feature_engineering` | Time features, leakage-safe history features, chronological split, preprocessing |
| `05_regression_modeling` | 6 regressors + tuning, MAE/MSE/RMSE/R², feature importance, permutation importance, SHAP |
| `06_classification_modeling` | Median-based target, class balance, 7 classifiers, 5 metrics, ROS/SMOTE/ADASYN, high-demand factors |
| `07_model_explainability` | Feature importance, SHAP, LIME, SHAP vs LIME comparison and stability |
| `08_demand_forecasting` | Daily series analysis, Seasonal Naive / Holt-Winters / SARIMA / Prophet, 30-day forecast |

Model evaluation is part of notebooks 05, 06 and 08, class imbalance handling is in notebook 06, and business insights are in the project report.

---

## Setup

Requires **Python 3.12** (tested on Windows 11).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

No API keys or credentials are needed.

## How to run

### 1. Build data, models and results

```bash
python main.py                      # all steps, about 10–15 minutes
```

| Step | Command | Output |
|---|---|---|
| Clean | `python main.py --steps clean` | `data/cleaned/` |
| Features | `python main.py --steps features` | `data/processed/`, `models/preprocessing/` |
| Models | `python main.py --steps models` | `models/`, `reports/model_comparison/`, dashboard dataset |
| Forecast | `python main.py --steps forecast` | `reports/forecasting/` |

Add `--skip-resampling` to skip the Random Oversampling / SMOTE / ADASYN comparison.

### 2. Explore the notebooks (optional)

Open the notebooks in order (`01` → `08`) in Jupyter or VS Code. Notebooks 05, 06, 07 and 08 read files produced by notebook 04 or by `python main.py`.

### 3. Launch the dashboard

```bash
streamlit run streamlit/app.py
```

Then open http://localhost:8501.

| Page | What it shows |
|---|---|
| Overview | Usage KPIs, monthly demand, demand distribution, top locations and time periods |
| Location & Charger | Demand by location, charger type and company; heatmap; busiest and least-used chargers |
| Time Trends | Daily / weekly / monthly trends, weekday × hour heatmap, top locations over time |
| Demand Prediction | Predict kWh for a chosen charger, user, date and time, with a SHAP or LIME explanation |
| High-Demand Prediction | Probability that a session is high demand, with explanation and test-set confusion matrix |
| Demand Forecast | Forecast the next 7–90 days for any filtered selection, with intervals and a backtest |
| Model Performance | Regression, classification and forecasting comparisons, ROC curves |
| Feature Importance | Permutation and built-in importance; high vs normal demand session profiles |
| Explanations (SHAP & LIME) | Global SHAP, dependence plots, single-session SHAP and LIME |

Sidebar filters (date range, location, charger type, company, time of day, weekday/weekend) apply across the analysis pages, the test-set results and the forecast.

---

## Methodology notes

- **No data leakage.** The split is chronological. History features only use sessions that had *finished* before the current session started. Post-session columns (end time, duration) are never model inputs. The high-demand threshold (14.2 kWh) and the imputation values come from the training data only.
- **Class imbalance.** The median split gives a 1.00 : 1 ratio, so resampling is not needed. Random Oversampling and SMOTE were tested and change F1 by less than 0.002. ADASYN generates no samples on balanced data.
- **Forecast evaluation.** Demand fell about 25% in September 2022 after a year of growth. A single 60-day holdout therefore gives negative R² for every model. The rolling one-week-ahead backtest reflects how forecasts would be used operationally.
- **Assumptions.** `Demand` is treated as kWh. The 0/1 `ChargerType` and `ChargerCompany` codes are shown as "Type 0/1" and "Company 0/1" because their meaning is not documented.

## Code quality

```bash
python -m flake8          # PEP 8 checks (settings in .flake8, max line length 120)
```

## Requirements

numpy, pandas, pyarrow, scipy, matplotlib, seaborn, plotly, scikit-learn, xgboost, lightgbm, imbalanced-learn, joblib, statsmodels, prophet, shap, lime, streamlit, and ipykernel for the notebooks. `requirements.txt` pins the exact versions the results were produced with.
