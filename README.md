# FlowCast — Smart Traffic Flow Prediction System

A reproducible, single-corridor traffic analytics project built around the Northline Corridor data supplied with the project brief.

## What is included

- Three-source ingestion and validation (traffic, hourly weather, daily calendar).
- Deduplication, physically invalid reading handling, within-road imputation, weather-label normalisation and hourly-to-half-hourly joining.
- Congestion derivation using the specified volume / (capacity / 2) bands.
- Vehicle-mix JSON expansion, temporal encodings, lag features and trailing rolling statistics.
- NumPy gradient-descent linear regression, scikit-learn regression/classification baselines, XGBoost when installed, and an optional PyTorch LSTM.
- Chronological holdout evaluation, persisted models, model card, holdout predictions and data-quality report.
- Streamlit dashboard with nine analytical views plus data-quality/upload inspection.

## Architecture

```text
data/raw/*.csv
     |
     v
M1 Ingestion & validation
     |
     v
M2 Cleaning + joins  <--- hourly weather + daily calendar
     |
     v
M3 Feature engineering
     |
     +------> M4 EDA / quality report
     |
     +------> M5 Classical ML (NumPy, sklearn, XGBoost)
     |
     +------> M6 LSTM sequence model (PyTorch, optional)
                         |
                         v
                  persisted artifacts
                         |
                         v
                 M7 Streamlit dashboard
```

### Data relationships

- Traffic is the modelling grain: road segment × 30-minute window.
- Weather joins on `weather_station_id` / `station_id` and the floored hour; both half-hour windows share that hour's weather.
- Calendar joins on the normalised date.
- Congestion labels missing in the source are derived from `traffic_volume / (road_capacity / 2)`:
  - below 0.50: Free-flow
  - 0.50 to below 0.80: Moderate
  - 0.80 to below 1.00: Heavy
  - 1.00 and above: Severe

## Run in VS Code (Windows)

1. Extract `FlowCast.zip`.
2. Open the extracted **FlowCast** folder in VS Code (`File → Open Folder`).
3. Open **Terminal → New Terminal**.
4. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in that terminal:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
Then activate again.

5. Build the processed dataset and train models:

```powershell
python -m flowcast.cli all
```

For a quicker first run without LSTM:
`python -m flowcast.cli all --skip-deep`

6. Start the dashboard in a second terminal:

```powershell
streamlit run app.py
```

The dashboard opens in your browser. Keep the terminal running while using it.

## macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m flowcast.cli all
streamlit run app.py
```

## Useful commands

```bash
python -m flowcast.cli prepare       # clean and merge raw files
python -m flowcast.cli train         # train using saved processed data
python -m flowcast.cli all --skip-deep
pytest -q
```

## Outputs

- `artifacts/processed/flowcast_features.csv` — merged modelling table.
- `artifacts/reports/data_quality.json` — row counts, invalid values, duplicates and missingness.
- `artifacts/models/metrics.json` — measured holdout scores and split boundaries.
- `artifacts/models/model_card.json` — model lineage and limitations.
- `artifacts/models/test_predictions.csv` — held-out observed/predicted values and intervals.
- `artifacts/models/*.joblib` — fitted estimators and preprocessing pipelines.
- `artifacts/models/traffic_lstm.pt` — optional PyTorch sequence model.

## Evaluation and honest limitations

The test set is the latest chronological portion of the timeline; it is not randomly mixed with training rows. The validation window precedes the test window. Scalers are fitted on training rows only for classical models. The PRD targets (MAPE ≤ 12%, congestion macro-F1 ≥ 0.80 and accident ROC-AUC ≥ 0.75) are goals, not guaranteed outcomes.

Accident risk is a rare-event problem. The report includes the positive rate and ROC-AUC where both classes exist; review precision/recall and class support before operational use. The residual interval is a simple holdout-derived 90th percentile band, not a statistically calibrated guarantee. This is a batch decision-support prototype, not a live sensor integration or signal controller.

## Development plan

| Sprint | Work | Exit evidence |
|---|---|---|
| Week 1 | Ingest, validate, clean, merge, feature engineering, EDA | Processed data + quality report |
| Week 2 | NumPy baseline + classical regressors/classifiers | Model scoreboard + model cards |
| Week 3 | LSTM training and same-window benchmark | LSTM checkpoint + loss history |
| Week 4 | Dashboard, upload inspection, reporting, reproducibility | Working dashboard + tests + report |

## Tests

Run `pytest -q`. The included tests cover the from-scratch gradient-descent routine and temporal feature generation. Run the full CLI pipeline to test data integration and model training on the supplied dataset.
