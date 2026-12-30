"""Shared feature code for HarborWatch: load the features table and prepare it for the model."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "harborwatch.duckdb"

TRAIN_END = "2020-04-01"
VALID_END = "2020-06-21"

BASELINE_FEATURES = ["amount", "hour", "day_of_week", "category", "city_pop", "distance_km"]
MEMBER_FEATURES = [
    "prior_txns", "member_avg_amount", "amount_vs_usual", "amount_zscore",
    "member_night_share", "secs_since_last", "txns_last_24h", "amount_last_24h",
    "category_share", "prior_txns_at_merchant",
]
FEATURES = BASELINE_FEATURES + MEMBER_FEATURES


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df["ts"].dt.hour
    df["day_of_week"] = df["ts"].dt.dayofweek
    df["category"] = df["category"].astype("category")
    df["distance_km"] = distance_km(df["home_lat"], df["home_long"], df["merch_lat"], df["merch_long"])
    df["amount_vs_usual"] = df["amount"] / df["member_avg_amount"]
    df["amount_zscore"] = (df["amount"] - df["member_avg_amount"]) / df["member_std_amount"].replace(0, np.nan)
    df["category_share"] = df["prior_txns_in_category"] / df["prior_txns"].replace(0, np.nan)
    return df


def load_dataset() -> pd.DataFrame:
    """Read the features table built in 03 and add the model-ready columns."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.sql("SELECT * FROM features ORDER BY ts").df()
    con.close()
    return add_model_features(df)


def time_split(df: pd.DataFrame):
    train = df[df["ts"] < TRAIN_END]
    valid = df[(df["ts"] >= TRAIN_END) & (df["ts"] < VALID_END)]
    test = df[df["ts"] >= VALID_END]
    return train, valid, test