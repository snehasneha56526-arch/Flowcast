# FlowCast Architecture and Implementation Plan

## Component boundaries

| Module | Responsibility | Main code |
|---|---|---|
| M1 | Load source tables, enforce required fields and parse timestamps | `flowcast/data.py` |
| M2 | Remove duplicate keys, repair invalid readings, impute short gaps, harmonise categories, join weather/calendar | `flowcast/data.py` |
| M3 | Add cyclical time features, lags, rolling statistics, capacity and weather flags | `flowcast/data.py` |
| M4 | Persist quality statistics for review | `flowcast/cli.py` |
| M5 | NumPy linear regression, classical regressors, congestion and accident classifiers | `flowcast/train.py` |
| M6 | LSTM sequence regressor trained from random initial weights | `flowcast/train.py` |
| M7 | Operator dashboard and inspection/export workflows | `app.py` |

## Processing sequence

1. Read the calendar table, weather table and traffic table.
2. Parse traffic timestamps and weather timestamps (weather source uses day-first dates).
3. Keep the most complete duplicate road/time record.
4. Turn physically impossible volume, speed and occupancy values into missing values.
5. Interpolate short gaps per road and use per-road medians for remaining sensor gaps.
6. Standardise weather labels and fill weather station values in time order.
7. Join hourly weather to each half-hour window and daily calendar flags to the traffic record.
8. Derive missing congestion labels using the data dictionary thresholds.
9. Parse vehicle distribution JSON into numeric share columns.
10. Generate time, capacity, lag and rolling features in chronological order.
11. Split by time; train on earlier records and evaluate on the latest unseen period.
12. Persist models, model cards, metrics and holdout predictions.

## Training choices

- Regression: NumPy gradient descent, Linear Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost if available.
- Congestion: Decision Tree, Random Forest and SVM; headline metric is macro-F1.
- Accident risk: Random Forest probability output; headline metric is ROC-AUC where the holdout contains both classes.
- Deep learning: one-layer LSTM, 48 prior half-hour steps, dropout, Adam, MSE and early stopping. It is trained from scratch; no pretrained weights.

## Risk controls and known boundaries

- Feature lags and rolling statistics are shifted to use prior readings only.
- Classical preprocessing is fitted on the training period only.
- The LSTM standardisation statistics are computed from its earlier training period.
- The supplied data is historical; the dashboard labels observations and holdout forecasts accurately rather than calling them live.
- Upload currently validates and previews a supplied CSV; replacing raw source files and rerunning the pipeline is the supported refresh path.
- Deep learning is optional because PyTorch installation can be large and CPU training may take time.
