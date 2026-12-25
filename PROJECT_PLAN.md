# FlowCast Project Plan

## Goal
Deliver a reproducible, local workstation prototype that turns the three supplied Northline Corridor source tables into traffic analytics and model outputs.

## Work breakdown

### Phase 1 — Data engineering
- Inspect source schemas and data types.
- Validate keys, timestamps and numeric ranges.
- Resolve duplicate detector retries and impossible values.
- Impute recoverable gaps and document residual missingness.
- Align hourly weather and daily calendar signals.
- Save a processed dataset and quality report.

### Phase 2 — Feature and exploratory analysis
- Add cyclical hour/day encodings.
- Add segment-specific lags and prior-only rolling summaries.
- Add volume-to-capacity, headroom, rain and visibility indicators.
- Inspect distributions, correlations, temporal behaviour and segment differences.

### Phase 3 — Classical modelling
- Keep the latest time period untouched for final testing.
- Fit preprocessing on the earlier training slice only.
- Compare linear, tree, forest, boosting and SVM approaches.
- Report RMSE/MAE/MAPE/R², macro-F1, ROC-AUC and class support.
- Save the selected estimators and model cards.

### Phase 4 — Sequence modelling
- Create per-road sequences from 48 previous half-hour steps.
- Train a fresh LSTM with validation monitoring, dropout and early stopping.
- Compare against classical models on a compatible time window.
- Save training history and checkpoint.

### Phase 5 — Dashboard and release
- Implement all nine required analytical views.
- Include model diagnostics, confidence intervals, upload inspection and report download.
- Run tests and reproduce the pipeline from raw data.
- Review metrics against PRD success criteria; record unmet targets honestly.

## Acceptance checklist
- [ ] All three raw sources load and join.
- [ ] Data-quality report exists.
- [ ] Processed dataset exists.
- [ ] Classical model artifacts and metrics exist.
- [ ] LSTM checkpoint or explicit skipped/not-installed status exists.
- [ ] Dashboard launches and renders available data.
- [ ] Unit tests pass.
- [ ] Fresh environment reproduction instructions work.
