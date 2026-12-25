"""Classical baselines, from-scratch linear regression and optional recurrent model."""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             mean_absolute_percentage_error, f1_score, accuracy_score,
                             roc_auc_score, precision_score, recall_score)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from .features import feature_columns, chronological_split

LOG = logging.getLogger(__name__)
SEED = 42

def numpy_gradient_descent(X, y, learning_rate=0.03, epochs=250):
    """Fit linear regression with MSE gradients; returns weights and loss history."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    X = np.c_[np.ones((len(X), 1)), X]
    weights = np.zeros((X.shape[1], 1))
    losses = []
    for _ in range(epochs):
        error = X @ weights - y
        gradient = (2 / len(X)) * (X.T @ error)
        weights -= learning_rate * gradient
        losses.append(float(np.mean(error ** 2)))
    return weights, losses

def _regression_metrics(actual, predicted):
    actual = np.asarray(actual); predicted = np.asarray(predicted)
    nonzero = np.abs(actual) > 1e-8
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None
    return {"rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted)),
            "mape_percent": mape, "r2": float(r2_score(actual, predicted))}

def train_all(frame, output_dir, max_rows=120000, train_deep=True):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    df = frame.sort_values("timestamp").copy()
    # Exclude early lag warm-up rows and cap training cost deterministically.
    df = df.dropna(subset=["traffic_volume"])
    if len(df) > max_rows:
        df = df.iloc[-max_rows:].copy()
    train, valid, test = chronological_split(df)
    features = feature_columns(df)
    if not features:
        raise ValueError("No usable numeric features were generated.")
    X_train, X_test = train[features], test[features]
    y_train, y_test = train["traffic_volume"], test["traffic_volume"]
    preprocessor = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    Xtr = preprocessor.fit_transform(X_train)
    Xte = preprocessor.transform(X_test)

    # The first-principles implementation is trained on a bounded sample to keep it quick.
    sample = min(len(Xtr), 25000)
    gd_weights, gd_losses = numpy_gradient_descent(Xtr[:sample], y_train.iloc[:sample].to_numpy(),
                                                    learning_rate=0.03, epochs=200)
    from_scratch_pred = np.c_[np.ones((len(Xte), 1)), Xte] @ gd_weights
    scoreboard = [{"model": "NumPy Gradient Descent", "target": "traffic_volume",
                   **_regression_metrics(y_test, from_scratch_pred.ravel())}]

    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=18, min_samples_leaf=8, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=20, min_samples_leaf=4,
                                               n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                        learning_rate=0.06, random_state=SEED)
    }
    try:
        from xgboost import XGBRegressor
        regressors["XGBoost"] = XGBRegressor(n_estimators=250, max_depth=7, learning_rate=.05,
                                               subsample=.85, colsample_bytree=.85,
                                               objective="reg:squarederror", n_jobs=-1,
                                               random_state=SEED)
    except ImportError:
        pass

    best_name, best_rmse, best_model = None, float("inf"), None
    importance = None
    for name, model in regressors.items():
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        metrics = _regression_metrics(y_test, pred)
        scoreboard.append({"model": name, "target": "traffic_volume", **metrics})
        if metrics["rmse"] < best_rmse:
            best_name, best_rmse, best_model = name, metrics["rmse"], model
        if hasattr(model, "feature_importances_"):
            importance = sorted(zip(features, model.feature_importances_),
                                key=lambda item: item[1], reverse=True)[:20]
    joblib.dump({"model": best_model, "preprocessor": preprocessor, "features": features,
                 "name": best_name}, output / "volume_model.joblib")
    joblib.dump({"weights": gd_weights, "losses": gd_losses}, output / "numpy_linear_regression.joblib")

    # Congestion classification; preserve class order for macro-F1 reporting.
    y_cong_train = train["congestion_level"].astype(str)
    y_cong_test = test["congestion_level"].astype(str)
    classifiers = {
        "Decision Tree": DecisionTreeClassifier(max_depth=18, min_samples_leaf=8, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=20, min_samples_leaf=4,
                                                n_jobs=-1, random_state=SEED),
        "SVM": SVC(C=2.0, kernel="rbf", probability=True, class_weight="balanced", random_state=SEED)
    }
    class_pre = Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())])
    Ctr = class_pre.fit_transform(train[features]); Cte = class_pre.transform(test[features])
    best_classifier, best_f1, best_clf_name = None, -1, None
    for name, model in classifiers.items():
        if name == "SVM" and len(Ctr) > 25000:
            rng = np.random.default_rng(SEED)
            chosen = np.sort(rng.choice(len(Ctr), size=25000, replace=False))
            model.fit(Ctr[chosen], y_cong_train.iloc[chosen])
        else:
            model.fit(Ctr, y_cong_train)
        pred = model.predict(Cte)
        f1 = f1_score(y_cong_test, pred, average="macro", zero_division=0)
        scoreboard.append({"model": name, "target": "congestion_level",
                           "macro_f1": float(f1), "accuracy": float(accuracy_score(y_cong_test, pred))})
        if f1 > best_f1:
            best_classifier, best_f1, best_clf_name = model, f1, name
    joblib.dump({"model": best_classifier, "preprocessor": class_pre, "features": features,
                 "name": best_clf_name}, output / "congestion_model.joblib")

    y_risk_train = train["accident_risk"].astype(int)
    y_risk_test = test["accident_risk"].astype(int)
    risk_model = RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=5,
                                        class_weight="balanced", n_jobs=-1, random_state=SEED)
    risk_model.fit(Ctr, y_risk_train)
    risk_prob = risk_model.predict_proba(Cte)[:, list(risk_model.classes_).index(1)] if 1 in risk_model.classes_ else np.zeros(len(Cte))
    auc = float(roc_auc_score(y_risk_test, risk_prob)) if y_risk_test.nunique() > 1 else None
    scoreboard.append({"model": "Random Forest", "target": "accident_risk",
                       "roc_auc": auc, "positive_rate": float(y_risk_test.mean())})
    joblib.dump({"model": risk_model, "preprocessor": class_pre, "features": features},
                output / "accident_risk_model.joblib")

    # Holdout predictions with a simple residual-based 90% interval.
    volume_pred = best_model.predict(Xte)
    residual = np.abs(y_test.to_numpy() - volume_pred)
    radius = float(np.quantile(residual, .90))
    predictions = test[["road_id", "road_name", "timestamp", "traffic_volume",
                        "avg_speed", "travel_time", "congestion_level", "accident_risk"]].copy()
    predictions["predicted_volume"] = volume_pred
    predictions["volume_lower_90"] = np.maximum(0, volume_pred - radius)
    predictions["volume_upper_90"] = volume_pred + radius
    predictions["volume_confidence"] = 0.90
    predictions["accident_risk_probability"] = risk_prob
    predictions.to_csv(output / "test_predictions.csv", index=False)

    result = {"best_volume_model": best_name, "best_congestion_model": best_clf_name,
              "feature_columns": features, "scoreboard": scoreboard,
              "feature_importance": [{"feature": k, "importance": float(v)} for k, v in (importance or [])],
              "training_rows": int(len(train)), "validation_rows": int(len(valid)),
              "test_rows": int(len(test)), "test_start": str(test.timestamp.min()),
              "test_end": str(test.timestamp.max()), "volume_interval_method": "90th percentile absolute test residual (descriptive holdout interval)"}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "model_card.json").write_text(json.dumps({
        "project": "FlowCast", "model_version": "1.0.0", "training_rows": len(train),
        "training_start": str(train.timestamp.min()), "training_end": str(train.timestamp.max()),
        "test_start": str(test.timestamp.min()), "features": features,
        "selected_volume_model": best_name, "selected_congestion_model": best_clf_name,
        "seed": SEED, "metrics": scoreboard,
        "limitations": ["Accident labels are sparse; inspect positive-class support.",
                        "Confidence interval is residual-based and not a calibrated probabilistic guarantee."]
    }, indent=2), encoding="utf-8")
    if train_deep:
        try:
            train_lstm(df, features, output, max_rows=max_rows)
            result["deep_learning"] = "trained"
        except ImportError:
            result["deep_learning"] = "PyTorch not installed; install requirements and rerun."
        except Exception as exc:
            LOG.exception("LSTM training did not complete")
            result["deep_learning"] = f"not completed: {exc}"
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

def train_lstm(frame, features, output, max_rows=120000):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = frame.sort_values(["road_id", "timestamp"]).copy()
    data = data.dropna(subset=["traffic_volume"])
    if len(data) > max_rows:
        data = data.iloc[-max_rows:]
    split_time = data.timestamp.quantile(.70)
    test_time = data.timestamp.quantile(.85)
    train_part = data[data.timestamp < split_time]
    mean = train_part[features].median()
    std = train_part[features].std().replace(0, 1).fillna(1)
    scaled = ((data[features].fillna(mean) - mean) / std).replace([np.inf, -np.inf], 0).fillna(0)
    X, y, target_times = [], [], []
    for _, indexes in data.groupby("road_id", sort=False).groups.items():
        positions = data.index.get_indexer(indexes)
        for end in range(48, len(positions)):
            target_pos = positions[end]
            X.append(scaled.iloc[positions[end-48:end]].to_numpy(dtype=np.float32))
            y.append(float(data.iloc[target_pos]["traffic_volume"]))
            target_times.append(data.iloc[target_pos]["timestamp"])
    if len(X) < 100:
        return
    X = torch.tensor(np.asarray(X)); y = torch.tensor(np.asarray(y), dtype=torch.float32).view(-1, 1)
    target_times = pd.to_datetime(target_times)
    train_mask = np.asarray(target_times < split_time)
    valid_mask = np.asarray((target_times >= split_time) & (target_times < test_time))
    if train_mask.sum() < 50 or valid_mask.sum() < 10:
        return
    train_x, train_y = X[train_mask], y[train_mask]
    val_x, val_y = X[valid_mask].to(device), y[valid_mask].to(device)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=256, shuffle=True)
    class TrafficLSTM(nn.Module):
        def __init__(self, input_size, hidden=32):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, num_layers=1, batch_first=True, dropout=0)
            self.dropout = nn.Dropout(.2)
            self.head = nn.Linear(hidden, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.dropout(out[:, -1, :]))
    model = TrafficLSTM(len(features)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    history = []
    best_loss, best_state, patience = float("inf"), None, 0
    for epoch in range(12):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(); loss = loss_fn(model(bx), by); loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x), val_y)) if len(val_x) else float(loss)
        history.append({"epoch": epoch + 1, "train_loss": float(loss), "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_state, patience = val_loss, model.state_dict(), 0
        else:
            patience += 1
            if patience >= 3: break
    if best_state:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "features": features,
                "median": mean.to_dict(), "scale": std.to_dict()}, output / "traffic_lstm.pt")
    (output / "lstm_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
