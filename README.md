# RADIUUS — Adaptive Sales Forecasting
**ML-001 · Business intelligence / time-series machine learning · V4.0**

A local forecasting application that turns historical sales into actionable planning estimates. Designed for retailers, wholesalers and distributors, it combines automated model selection, chronological evaluation and an interactive English-language dashboard.

> Portfolio demonstration and foundation for custom forecasting engagements. Not a production-certified inventory automation system.

## Business problem

Retail teams need to estimate future demand without relying solely on intuition. This project forecasts daily sales for a selected branch and product category, supports 7-, 14- and 30-day planning horizons, and exposes forecast errors and uncertainty before business decisions are made.

## Capabilities

- CSV/XLSX ingestion with branch and product selection, validation and explicit missing-day handling.
- 19 candidate forecasting methods/configurations: LightGBM (log, raw and Poisson), two-stage occurrence × size, seasonal naive, weekly means/medians, Croston, SBA, TSB, and ensembles.
- Chronological tuning across three windows, separate final holdout, and refitting on the complete available series.
- WAPE, signed bias, MAE, RMSE, RMSLE and a business-oriented selection objective.
- Empirical prediction ranges and conservative quality warnings.
- English dashboard: Overview, Model Evaluation, Forecast Data and Case Study; light/dark themes and screenshot view.
- Local saved runs and CSV/XLSX/model export; no paid inference API.

## Architecture

```mermaid
flowchart LR
    A[CSV / XLSX] --> B[Validation and daily series]
    B --> C[Calendar and lag features]
    C --> D[19 forecasting candidates]
    D --> E[Three chronological tuning windows]
    E --> F[Separate holdout evaluation]
    F --> G[Refit and forecast]
    G --> H[Dashboard and reports]
```

The forecasting engine runs on CPU. Models are fitted per selected series rather than one global model. The business-data workflow does not require external oil-price or promotion features.

## Evaluation

Dataset: [Corporación Favorita — Store Sales Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data). The demonstration uses historical retail data from Ecuador (2013–2017; 54 stores, 33 product families in the original competition data).

### Final dashboard checks (30-day horizon)

Five user-reported V4 holdout checks on the Favorita dataset:

| Store | Product family | WAPE | Signed bias |
| ---: | --- | ---: | ---: |
| 1 | Grocery I | 12.0% | +8.2% |
| 10 | Beverages | 17.9% | -12.6% |
| 20 | Dairy | 13.1% | +12.0% |
| 30 | Produce | 16.5% | +11.1% |
| 40 | Bread/Bakery | 20.9% | -17.0% |
| | Unweighted mean | **16.08%** | **12.18% absolute** |

Four of five meet the internal WAPE threshold of 20%; one meets both WAPE and absolute bias thresholds (10%). These are selected historical checks, not a random sample or an external client pilot. They are not evidence of universal accuracy. The displayed Grocery I example reports RMSLE 0.1699 and remains flagged for review because its business objective does not beat the seasonal-naive baseline.

### Wider benchmark

A separate 12-series experiment, including sparse demand, found V4 mean WAPE of approximately 45.8% and mean absolute bias of 15.1% across 11 series with positive actual totals. V4 outperformed seasonal naive on the business score in 4 of those 11 series. Low-volume BOOKS materially affects the averages. HARDWARE store 40 returned WAPE 56.4% and bias -28.2%. V3 and V4 used different selection objectives, and some holdouts were reused across iterations. Improvements should not be attributed exclusively to algorithm changes.

### Metric definitions

- **WAPE** = sum of absolute forecast errors / sum of actual sales.
- **Signed bias** = (sum of forecasts − sum of actuals) / sum of actuals; positive means overforecast.
- **RMSLE** = root mean squared error between log1p actuals and log1p predictions.
- WAPE and bias are undefined when the actual total is zero. Empirical ranges do not guarantee nominal coverage.

## Getting started

Use Python 3.11 or 3.12. Install dependencies in a virtual environment.

```bash
git clone https://github.com/ignatiusarwalembun/Sales-Forecasting.git
cd Sales-Forecasting
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8501. On Windows, the included `START_WINDOWS.bat` can set up the environment and launch the app.

**Try without downloading Kaggle data:** select Company data, download the [synthetic sample CSV](dashboard/sample.csv), upload it, enter a company name, inspect the available series and click **Train & Forecast**. The sample is generated for software testing; its results are not the Favorita benchmark.

For the Favorita demo, obtain the dataset from the official competition page under its applicable rules, then place train.csv, stores.csv and holidays_events.csv in data/. The full raw dataset, trained pickle files and saved runs are deliberately excluded from public distribution. Use your own CSV/XLSX for business data; the model trains locally.

### Business data format

```csv
date,sales,branch,product
2026-01-01,120,Jakarta,SKU001
2026-01-02,135,Jakarta,SKU001
2026-01-03,0,Jakarta,SKU001
```

The example is illustrative and too short for training. Required: date (YYYY-MM-DD), sales (nonnegative numeric, consistent unit). Branch and product are optional. Use at least 118, 146 or 210 calendar days for 7-, 14- or 30-day forecasts respectively; 6–12 months or more is preferable. Missing records are not necessarily zero sales. Verify stockouts, closures, returns and duplicate transactions before training.

## Repository layout

```text
Sales-Forecasting/
├── app.py                  # local HTTP application and export endpoints
├── src/
│   ├── forecast.py         # V4 model selection, training and evaluation
│   ├── forecast_v1.py      # Phase 05 baseline and shared preprocessing
│   └── business.py         # ingestion, series selection and saved runs
├── dashboard/
│   ├── index.html          # English responsive dashboard
│   ├── options.json        # demo store/category selectors
│   └── sample.csv          # synthetic example, not Favorita data
├── data/README.md          # official dataset setup
├── reports/v4_benchmark.md # aggregate benchmark and limitations
├── benchmark_v4.py         # reproduce the selected historical benchmark
├── tests/test_forecast.py  # local smoke tests with synthetic data
├── requirements.txt
└── START_WINDOWS.bat
```

Run the synthetic smoke tests with `python -m unittest discover -s tests -v`. To reproduce the historical benchmark after obtaining the required data, run `python benchmark_v4.py` from the repository root. Results depend on dependency versions and the input data.

## Technology

Python · pandas · NumPy · LightGBM · scikit-learn · joblib · openpyxl · HTML/CSS/JavaScript/SVG · local HTTP server.

## Operational boundaries

This is a local, single-workstation decision-support prototype. It binds to loopback, has no team authentication or encryption at rest, and must not be exposed directly to the internet. Use a client-specific pilot and business-defined error thresholds before operational deployment. Sales are not necessarily unconstrained demand. Promotions, inventory and lead times require additional data; the application is not an automatic stock-ordering system. Do not load untrusted pickle files.

## Attribution and use

Research baseline: a Kaggle notebook titled *Time Series Sales Forecasting with LightGBM*. The original notebook and its annotated derivative are not redistributed here pending verification of the original author and license. This portfolio extends the initial forecasting concept with a per-series engine, model selection, holdout evaluation, business quality controls and a local application, developed with AI assistance.

Dataset rights and competition rules remain with the respective owners. No license is granted here for third-party data or derived models; commercial data use requires appropriate permissions. Dashboard presentation references: [panyashree12/Sales-Forecasting](https://github.com/panyashree12/Sales-Forecasting), [Fy1zN/SalesForecasting](https://github.com/Fy1zN/SalesForecasting), [RetailSense Lite](https://github.com/Veladicodes/RetailSense_Lite).

## Contact

RADIUUS · ML-001 | Custom sales forecasting and business intelligence projects.

[GitHub profile](https://github.com/ignatiusarwalembun)
