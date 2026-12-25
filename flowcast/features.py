"""Feature selection and chronological split helpers."""
import numpy as np
import pandas as pd

DROP_FEATURES = {
    "traffic_volume", "avg_speed", "travel_time", "accident_count", "vehicle_count",
    "congestion_level", "accident_risk", "timestamp", "date", "time",
    "road_name", "road_id", "weather_station_id", "weather_station_id",
    "holiday_name", "event_name"
}

def feature_columns(frame):
    numeric = frame.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in DROP_FEATURES
            and not c.startswith("traffic_volume_lag_") is False] if False else [
                c for c in numeric if c not in DROP_FEATURES
                and (c.startswith("traffic_volume_lag_")
                     or c.startswith("traffic_volume_rolling_")
                     or c.startswith("avg_speed_lag_")
                     or c.startswith("avg_speed_rolling_")
                     or c in {"latitude", "longitude", "occupancy", "signal_timing",
                              "road_capacity", "temperature", "rainfall", "visibility",
                              "public_holiday", "event_flag", "roadwork_flag", "hour",
                              "day_of_week", "is_weekend", "hour_sin", "hour_cos",
                              "dow_sin", "dow_cos", "is_peak", "volume_capacity_ratio",
                              "rain_flag", "low_visibility_flag"}
                     or c.startswith("vehicle_"))
            ]

def chronological_split(frame, test_fraction=0.15, validation_fraction=0.15):
    times = np.sort(frame["timestamp"].dropna().unique())
    test_start = times[int(len(times) * (1 - test_fraction))]
    validation_start = times[int(len(times) * (1 - test_fraction - validation_fraction))]
    train = frame[frame.timestamp < validation_start].copy()
    valid = frame[(frame.timestamp >= validation_start) & (frame.timestamp < test_start)].copy()
    test = frame[frame.timestamp >= test_start].copy()
    return train, valid, test
