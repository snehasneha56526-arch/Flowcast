# FlowCast Technical Report

## Executive summary
Fill from `artifacts/models/metrics.json` after running the pipeline.

## Dataset and preparation
Describe actual source row counts, duplicate counts, invalid readings, imputation, join coverage and final modelling row count using `artifacts/reports/data_quality.json`.

## Exploratory findings
Add distributions, hourly patterns, road differences, weather comparisons and correlation observations from the processed data.

## Architecture
See `ARCHITECTURE.md`.

## Models and mathematics
Explain NumPy gradient descent, classical regressors/classifiers, the LSTM recurrence and loss, and the selected model per target.

## Evaluation
Report chronological train/validation/test boundaries and actual metrics. Compare each result with the PRD thresholds; do not claim a target was met unless the measured value supports it.

## Limitations and next steps
Discuss rare accident events, interval calibration, sensor availability, model drift and the fact that this release is batch/offline.
