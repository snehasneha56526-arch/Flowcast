"""Loading, validation, cleaning and joining of the three corridor source tables."""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
CONGESTION_ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]

def _read_csv(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Required source file not found: {path}")
    return pd.read_csv(path)

def _normalise_weather(value):
    value = str(value).strip().lower()
    if value in {"rain", "rainy", "raining", "rainfall"}:
        return "Rain"
    if value in {"fog", "foggy", "mist", "misty"}:
        return "Fog"
    if value in {"cloud", "cloudy", "overcast"}:
        return "Cloudy"
    if value in {"clear", "sunny", "fair"}:
        return "Clear"
    return "Unknown"

def _parse_vehicle_mix(value):
    try:
        parsed = json.loads(value) if isinstance(value, str) else {}
        return {f"vehicle_{str(k).lower()}_share": float(v) for k, v in parsed.items()}
    except (ValueError, TypeError, json.JSONDecodeError):
        return {}

def load_and_prepare(traffic_path, weather_path, calendar_path, output_path=None):
    traffic = _read_csv(traffic_path)
    weather = _read_csv(weather_path)
    calendar = _read_csv(calendar_path)

    required = {"road_id", "date", "time", "traffic_volume", "avg_speed",
                "occupancy", "road_capacity", "weather_station_id"}
    missing = required - set(traffic.columns)
    if missing:
        raise ValueError(f"Traffic file is missing required columns: {sorted(missing)}")

    report = {"source_rows": {"traffic": int(len(traffic)), "weather": int(len(weather)),
                              "calendar": int(len(calendar))}}
    traffic["timestamp"] = pd.to_datetime(
        traffic["date"].astype(str).str.strip() + " " + traffic["time"].astype(str).str.strip(),
        errors="coerce"
    )
    traffic = traffic.dropna(subset=["timestamp", "road_id"]).copy()
    traffic["traffic_volume"] = pd.to_numeric(traffic["traffic_volume"], errors="coerce")
    traffic["avg_speed"] = pd.to_numeric(traffic["avg_speed"], errors="coerce")
    traffic["occupancy"] = pd.to_numeric(traffic["occupancy"], errors="coerce")
    traffic["road_capacity"] = pd.to_numeric(traffic["road_capacity"], errors="coerce")

    # Keep the most complete detector retry for each segment/window.
    before = len(traffic)
    traffic["_completeness"] = traffic.notna().sum(axis=1)
    traffic = (traffic.sort_values("_completeness")
               .drop_duplicates(["road_id", "timestamp"], keep="last")
               .drop(columns="_completeness"))
    report["duplicate_rows_removed"] = int(before - len(traffic))

    # Impossible physical readings are treated as missing, not silently clipped.
    bad_volume = traffic["traffic_volume"] < 0
    bad_speed = (traffic["avg_speed"] < 0) | (traffic["avg_speed"] > 200)
    bad_occupancy = (traffic["occupancy"] < 0) | (traffic["occupancy"] > 100)
    report["invalid_values"] = {"negative_volume": int(bad_volume.sum()),
                                "impossible_speed": int(bad_speed.sum()),
                                "invalid_occupancy": int(bad_occupancy.sum())}
    traffic.loc[bad_volume, "traffic_volume"] = np.nan
    traffic.loc[bad_speed, "avg_speed"] = np.nan
    traffic.loc[bad_occupancy, "occupancy"] = np.nan

    # Missing observations are filled within each road in chronological order.
    traffic = traffic.sort_values(["road_id", "timestamp"]).copy()
    for column in ["traffic_volume", "avg_speed", "occupancy", "travel_time"]:
        if column in traffic:
            traffic[column] = traffic.groupby("road_id", sort=False)[column].transform(
                lambda s: s.interpolate(limit=4, limit_direction="both")
            )
            traffic[column] = traffic[column].fillna(
                traffic.groupby("road_id")[column].transform("median")
            )

    traffic["date_key"] = traffic["timestamp"].dt.normalize()
    weather["weather_timestamp"] = pd.to_datetime(
        weather["date"].astype(str).str.strip() + " " + weather["time"].astype(str).str.strip(),
        dayfirst=True, errors="coerce"
    )
    weather = weather.dropna(subset=["weather_timestamp", "station_id"]).copy()
    weather["weather_condition"] = weather["weather_condition"].map(_normalise_weather)
    for col in ["temperature", "rainfall", "visibility"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
        weather[col] = weather.groupby("station_id")[col].transform(
            lambda s: s.interpolate(limit_direction="both").ffill().bfill()
        )
    traffic["weather_timestamp"] = traffic["timestamp"].dt.floor("h")
    weather = weather.drop_duplicates(["station_id", "weather_timestamp"], keep="last")
    merged = traffic.merge(
        weather.drop(columns=["date", "time"], errors="ignore"),
        left_on=["weather_station_id", "weather_timestamp"],
        right_on=["station_id", "weather_timestamp"], how="left", validate="many_to_one"
    ).drop(columns=["station_id", "weather_timestamp", "weather_station_id"], errors="ignore")

    calendar["date_key"] = pd.to_datetime(calendar["date"], errors="coerce").dt.normalize()
    calendar = calendar.drop_duplicates("date_key", keep="last")
    merged = merged.merge(calendar.drop(columns="date", errors="ignore"),
                          on="date_key", how="left", validate="many_to_one")
    merged = merged.drop(columns=["date_key"], errors="ignore")

    for col in ["public_holiday", "event_flag", "roadwork_flag"]:
        if col not in merged:
            merged[col] = 0
        merged[col] = merged[col].fillna(0).astype(int)
    for col in ["holiday_name", "event_name"]:
        if col not in merged:
            merged[col] = ""
        merged[col] = merged[col].fillna("")
    if "weather_condition" not in merged:
        merged["weather_condition"] = "Unknown"
    merged["weather_condition"] = merged["weather_condition"].fillna("Unknown")

    # Recover missing congestion labels from the specified volume/capacity bands.
    ratio = merged["traffic_volume"] / (merged["road_capacity"] / 2).replace(0, np.nan)
    derived = pd.cut(ratio, bins=[-np.inf, .5, .8, 1.0, np.inf],
                     labels=CONGESTION_ORDER, right=False)
    if "congestion_level" not in merged:
        merged["congestion_level"] = np.nan
    blank = merged["congestion_level"].isna() | merged["congestion_level"].astype(str).str.strip().eq("")
    merged.loc[blank, "congestion_level"] = derived[blank].astype("object")
    merged["congestion_level"] = merged["congestion_level"].astype(str).str.strip()
    merged.loc[~merged["congestion_level"].isin(CONGESTION_ORDER), "congestion_level"] = np.nan
    merged["congestion_level"] = merged.groupby("road_id")["congestion_level"].transform(
        lambda s: s.ffill().bfill()
    )
    merged["congestion_level"] = merged["congestion_level"].fillna("Moderate")

    # Parse the nested JSON field into stable numeric columns.
    if "vehicle_type_dist" in merged:
        mixes = pd.DataFrame([_parse_vehicle_mix(v) for v in merged["vehicle_type_dist"]], index=merged.index)
        merged = pd.concat([merged, mixes], axis=1)
        merged = merged.drop(columns=["vehicle_type_dist"])
    report["rows_after_cleaning"] = int(len(merged))
    report["missing_after_cleaning"] = {k: int(v) for k, v in merged.isna().sum().items() if v}
    report["date_range"] = [str(merged["timestamp"].min()), str(merged["timestamp"].max())]

    merged = engineer_features(merged)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output_path, index=False)
    return merged, report

def engineer_features(frame):
    df = frame.sort_values(["road_id", "timestamp"]).copy()
    ts = df["timestamp"]
    hour = ts.dt.hour + ts.dt.minute / 60
    dow = ts.dt.dayofweek
    df["hour"] = hour
    df["day_of_week"] = dow
    df["is_weekend"] = (dow >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["is_peak"] = hour.between(7, 10) | hour.between(16, 20)
    df["is_peak"] = df["is_peak"].astype(int)
    capacity = (df["road_capacity"] / 2).replace(0, np.nan)
    df["volume_capacity_ratio"] = df["traffic_volume"] / capacity
    df["capacity_headroom"] = capacity - df["traffic_volume"]
    df["rain_flag"] = (df.get("rainfall", 0).fillna(0) > 0).astype(int)
    df["low_visibility_flag"] = (df.get("visibility", pd.Series(9999, index=df.index)) < 1000).astype(int)
    for col in ["traffic_volume", "avg_speed"]:
        grouped = df.groupby("road_id", sort=False)[col]
        for lag in [1, 2, 48]:
            df[f"{col}_lag_{lag}"] = grouped.shift(lag)
        for window in [4, 8]:
            df[f"{col}_rolling_mean_{window}"] = grouped.transform(
                lambda s: s.shift(1).rolling(window, min_periods=1).mean()
            )
            df[f"{col}_rolling_std_{window}"] = grouped.transform(
                lambda s: s.shift(1).rolling(window, min_periods=2).std()
            )
    df["accident_risk"] = (pd.to_numeric(df["accident_count"], errors="coerce").fillna(0) > 0).astype(int)
    df["travel_time"] = pd.to_numeric(df.get("travel_time"), errors="coerce")
    df["travel_time"] = df["travel_time"].fillna(
        (pd.to_numeric(df.get("latitude", 0), errors="coerce") * 0 + 1)
    )
    df = df.replace([np.inf, -np.inf], np.nan)
    return df
