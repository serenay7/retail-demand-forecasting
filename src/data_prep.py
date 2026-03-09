"""
data_prep.py
------------
Load and clean the Rossmann store sales dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and store metadata CSVs."""
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["Date"], low_memory=False)
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["Date"], low_memory=False)
    store = pd.read_csv(DATA_DIR / "store.csv")
    return train, test, store


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the training set:
    - Remove rows where the store was closed (Sales == 0 and Open == 0)
    - Drop rows with missing Sales
    """
    df = df.copy()

    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].reset_index(drop=True)
    df = df.dropna(subset=["Sales"])
    df["StateHoliday"] = df["StateHoliday"].astype(str)

    return df


def merge_store_info(df: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    """Left-join store metadata onto the main dataframe."""
    df = df.merge(store, on="Store", how="left")

    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].max() * 2)

    for col in ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]:
        df[col] = df[col].fillna(0).astype(int)

    for col in ["Promo2SinceWeek", "Promo2SinceYear"]:
        df[col] = df[col].fillna(0).astype(int)

    df["PromoInterval"] = df["PromoInterval"].fillna("")

    return df


def prepare(split_date: str = "2015-06-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full preparation pipeline.
    Returns (train_df, val_df) split by date.
    """
    train_raw, _, store = load_data()
    df = clean_train(train_raw)
    df = merge_store_info(df, store)
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    train_df = df[df["Date"] < split_date].copy()
    val_df = df[df["Date"] >= split_date].copy()

    print(f"Train: {len(train_df):,} rows | Val: {len(val_df):,} rows")
    return train_df, val_df


if __name__ == "__main__":
    train_df, val_df = prepare()
    print(train_df.head())
