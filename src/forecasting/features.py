import os

import numpy as np
import pandas as pd

LAGS = [0, 1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
EXOGENOUS_LAGS = [0, 1, 6, 24, 168]
PROCESSED_DIR = os.path.join("data", "processed")


def load_exogenous(region, index):
    """Load causal grid-mix features available alongside the carbon series."""
    path = os.path.join(PROCESSED_DIR, f"{region.lower()}_clean.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the data-cleaning pipeline first.")

    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df.drop(columns=["carbon_intensity", "forecast"], errors="ignore")

    if "total_mw" in df and "demand_mw" in df:
        generation = [
            column for column in df.columns
            if column.endswith("_mw") and column not in {"total_mw", "demand_mw"}
        ]
        total = df["total_mw"].replace(0, np.nan)
        exogenous = pd.DataFrame(index=df.index)
        for column in generation:
            exogenous[f"{column[:-3]}_share"] = df[column] / total
        exogenous["demand_ratio"] = df["demand_mw"] / total
    else:
        share_columns = [column for column in df if column.endswith("_perc")]
        exogenous = df[share_columns].astype(float)

    if exogenous.empty:
        raise ValueError(f"{path} does not contain usable generation-mix or demand features")

    exogenous = exogenous.reindex(index)
    external_path = os.path.join(PROCESSED_DIR, f"{region.lower()}_external.csv")
    if os.path.exists(external_path):
        external = pd.read_csv(external_path, parse_dates=["timestamp"])
        external = external.set_index("timestamp").sort_index().reindex(index)
        external = external.select_dtypes(include=[np.number])
        if not external.empty:
            exogenous = exogenous.join(external, how="left")
    exogenous["grid_features_missing"] = exogenous.isna().any(axis=1).astype(float)
    exogenous = exogenous.ffill()
    if exogenous.isna().to_numpy().any():
        raise ValueError(f"{path} has leading missing exogenous values after alignment")
    return exogenous.astype(float)


def make_features(ci, horizon, exogenous=None):
    ci = ci.astype(float)
    X = pd.DataFrame(index=ci.index)
    for k in LAGS:
        X[f"lag_{k}"] = ci.shift(k)
    X["roll_mean_24"] = ci.rolling(24).mean()
    X["roll_std_24"] = ci.rolling(24).std()
    X["roll_mean_48"] = ci.rolling(48).mean()
    X["roll_mean_168"] = ci.rolling(168).mean()
    X["roll_std_168"] = ci.rolling(168).std()
    X["trend_24"] = ci - ci.shift(24)
    X["trend_6"] = ci - ci.shift(6)
    k24 = -(-horizon // 24) * 24 - horizon
    k168 = -(-horizon // 168) * 168 - horizon
    X["same_hour_yesterday"] = ci.shift(k24)
    X["same_hour_last_week"] = ci.shift(k168)

    target_time = ci.index + pd.Timedelta(hours=horizon)
    hour = target_time.hour.values
    dow = target_time.dayofweek.values
    month = target_time.month.values
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    X["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    X["month_sin"] = np.sin(2 * np.pi * month / 12)
    X["month_cos"] = np.cos(2 * np.pi * month / 12)

    if exogenous is not None and not exogenous.empty:
        aligned = exogenous.reindex(ci.index)
        if aligned.isna().to_numpy().any():
            raise ValueError("Exogenous features must align with the carbon-intensity index")
        for column in aligned:
            for lag in EXOGENOUS_LAGS:
                X[f"{column}_lag_{lag}"] = aligned[column].shift(lag)
            X[f"{column}_roll_mean_24"] = aligned[column].rolling(24).mean()
    return X


def make_supervised(ci, horizon, exogenous=None):
    X = make_features(ci, horizon, exogenous)
    y = ci.shift(-horizon).rename("y")
    data = X.join(y).dropna()
    return data.drop(columns="y"), data["y"]