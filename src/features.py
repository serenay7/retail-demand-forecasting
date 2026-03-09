"""
features.py
-----------
Feature engineering pipeline
"""

import pandas as pd
import numpy as np


# ── Calendar features 

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["DayOfWeek"] = df["Date"].dt.dayofweek          # 0=Mon … 6=Sun
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfMonth"] = df["Date"].dt.day
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    df["IsPublicHoliday"] = (df["StateHoliday"].isin(["a", "b", "c"])).astype(int)
    df["IsSchoolHoliday"] = df["SchoolHoliday"].astype(int)

    return df


# ── Lag & rolling features

def add_lag_features(df: pd.DataFrame, lags: list[int] = [7, 14, 28]) -> pd.DataFrame:
    """
    Add lag features per store.
    NOTE: Must be called AFTER sorting by (Store, Date).
    """
    df = df.copy()
    for lag in lags:
        df[f"Sales_lag_{lag}"] = (
            df.groupby("Store")["Sales"]
            .shift(lag)
        )
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: list[int] = [7, 28]
) -> pd.DataFrame:
    """Rolling mean and std of Sales per store (computed on shifted series to avoid leakage)."""
    df = df.copy()
    for w in windows:
        shifted = df.groupby("Store")["Sales"].shift(1)
        df[f"Sales_rolling_mean_{w}"] = (
            shifted.groupby(df["Store"]).transform(lambda x: x.rolling(w, min_periods=1).mean())
        )
        df[f"Sales_rolling_std_{w}"] = (
            shifted.groupby(df["Store"]).transform(lambda x: x.rolling(w, min_periods=1).std())
        )
    return df


# ── Store & promo features

def add_store_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["StoreType"] = df["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3}).fillna(-1).astype(int)
    df["Assortment"] = df["Assortment"].map({"a": 0, "b": 1, "c": 2}).fillna(-1).astype(int)

    df["CompetitionOpenMonths"] = (
        12 * (df["Year"] - df["CompetitionOpenSinceYear"].replace(0, np.nan))
        + (df["Month"] - df["CompetitionOpenSinceMonth"].replace(0, np.nan))
    ).fillna(0).clip(lower=0)

    return df


def add_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # is the store currently running Promo2 this month?
    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
        "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
        "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }

    def _is_promo2_active(row):
        if row["Promo2"] == 0 or not row["PromoInterval"]:
            return 0
        months = [month_map[m] for m in row["PromoInterval"].split(",") if m in month_map]
        return int(row["Month"] in months)

    df["IsPromo2Active"] = df.apply(_is_promo2_active, axis=1)

    return df


# ── Full pipeline

FEATURE_COLS = [
    # Calendar
    "DayOfWeek", "Month", "Year", "WeekOfYear", "DayOfMonth",
    "IsWeekend", "IsPublicHoliday", "IsSchoolHoliday",
    # Promo
    "Promo", "IsPromo2Active",
    # Store metadata
    "StoreType", "Assortment", "CompetitionDistance", "CompetitionOpenMonths",
    # Lags
    "Sales_lag_7", "Sales_lag_14", "Sales_lag_28",
    # Rolling
    "Sales_rolling_mean_7", "Sales_rolling_mean_28",
    "Sales_rolling_std_7", "Sales_rolling_std_28",
]

TARGET_COL = "Sales"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply full feature engineering pipeline."""
    df = add_calendar_features(df)
    df = add_store_features(df)
    df = add_promo_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    return df


def get_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix and target, dropping rows with NaN lags."""
    df = build_features(df)
    df = df.dropna(subset=FEATURE_COLS)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


if __name__ == "__main__":
    from data_prep import prepare
    train_df, val_df = prepare()
    X_train, y_train = get_X_y(train_df)
    print(f"Feature matrix shape: {X_train.shape}")
    print(X_train.head())
