"""
model.py
--------
Model training, evaluation, and comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from xgboost import XGBRegressor


# ── Metrics

def rmspe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Percentage Error — the Rossmann competition metric."""
    mask = y_true != 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))


def evaluate(y_true: pd.Series, y_pred: np.ndarray, model_name: str = "") -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred)
    rmspe_val = rmspe(y_true.values, y_pred)
    print(f"[{model_name}] RMSE={rmse:.1f} | MAPE={mape:.3f} | RMSPE={rmspe_val:.4f}")
    return {"model": model_name, "rmse": rmse, "mape": mape, "rmspe": rmspe_val}


# ── Baseline

def baseline_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
    """
    Naive baseline: for each (Store, DayOfWeek), use the mean Sales from training data.
    """
    mean_sales = (
        train_df.groupby(["Store", "DayOfWeek"])["Sales"]
        .mean()
        .reset_index()
        .rename(columns={"Sales": "Sales_baseline"})
    )
    val = val_df[["Store", "DayOfWeek"]].copy()
    val = val.merge(mean_sales, on=["Store", "DayOfWeek"], how="left")
    val["Sales_baseline"] = val["Sales_baseline"].fillna(train_df["Sales"].mean())
    return val["Sales_baseline"].values


# ── Models

def train_linear(X_train, y_train) -> LinearRegression:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators: int = 100) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=False,
    )
    return model


# ── Feature importance plot

def plot_feature_importance(model, feature_names: list[str], top_n: int = 15):
    importances = model.feature_importances_
    idx = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color="#2563eb",
        alpha=0.85,
    )
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Features (XGBoost)")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    print("Saved: feature_importance.png")


# ── Main

if __name__ == "__main__":
    from data_prep import prepare
    from features import get_X_y, FEATURE_COLS

    print("Loading and preparing data...")
    train_df, val_df = prepare()

    print("Engineering features...")
    X_train, y_train = get_X_y(train_df)
    X_val, y_val = get_X_y(val_df)

    results = []

    # Baseline
    baseline_preds = baseline_predict(train_df, val_df.loc[X_val.index])
    results.append(evaluate(y_val, baseline_preds, "Baseline"))

    # Linear Regression
    print("Training Linear Regression...")
    lr = train_linear(X_train, y_train)
    results.append(evaluate(y_val, lr.predict(X_val).clip(0), "LinearRegression"))

    # Random Forest
    print("Training Random Forest (this may take a minute)...")
    rf = train_random_forest(X_train, y_train, n_estimators=100)
    results.append(evaluate(y_val, rf.predict(X_val).clip(0), "RandomForest"))

    # XGBoost
    print("Training XGBoost...")
    xgb = train_xgboost(X_train, y_train)
    results.append(evaluate(y_val, xgb.predict(X_val).clip(0), "XGBoost"))

    # Summary table
    print("\n── Model Comparison ──────────────────────")
    summary = pd.DataFrame(results).set_index("model")
    print(summary.round(4).to_string())

    # Feature importance
    plot_feature_importance(xgb, FEATURE_COLS)
