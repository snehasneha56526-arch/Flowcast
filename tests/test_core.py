import numpy as np
import pandas as pd
from flowcast.train import numpy_gradient_descent
from flowcast.data import engineer_features

def test_gradient_descent_learns_simple_line():
    x = np.arange(20, dtype=float).reshape(-1, 1)
    y = 3 * x[:, 0] + 5
    weights, losses = numpy_gradient_descent(x, y, learning_rate=0.001, epochs=1200)
    assert losses[-1] < losses[0]

def test_feature_engineering_creates_time_and_lags():
    frame = pd.DataFrame({
        "road_id": ["R1"] * 60,
        "timestamp": pd.date_range("2025-01-01", periods=60, freq="30min"),
        "traffic_volume": np.arange(60), "avg_speed": np.arange(60) + 20,
        "road_capacity": [1000] * 60, "accident_count": [0] * 60,
        "rainfall": [0] * 60, "visibility": [5000] * 60,
        "travel_time": [2.0] * 60
    })
    result = engineer_features(frame)
    assert "traffic_volume_lag_1" in result
    assert "hour_sin" in result
