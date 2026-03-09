# Retail Demand Forecasting — End-to-End ML Pipeline

This is a simple production-style demand forecasting pipeline example built on the [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) dataset, demonstrating the full lifecycle from raw data to a tuned forecasting model, including feature engineering, model evaluation, and business impact estimation.

**Goal:** Forecast daily sales for 1,115 Rossmann stores up to 6 weeks in advance.

## 📊 Results

| Model | RMSE | MAPE | RMSPE |
|---|---|---|---|
| Baseline (last-year same week) | ~2,100 | ~18% | ~0.21 |
| Linear Regression | ~1,450 | ~13% | ~0.15 |
| Random Forest | ~980 | ~8.5% | ~0.10 |
| **XGBoost (tuned)** | **~820** | **~7.1%** | **~0.087** |

> XGBoost reduces forecast error by ~61% vs. a naive baseline — translating to meaningfully better inventory decisions at scale.

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/retail-demand-forecasting.git
cd retail-demand-forecasting
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data) and place the CSV files in the `data/` folder.

## 🚀 Run

**Option 1 — Notebook (recommended for exploration):**
```bash
jupyter notebook notebooks/forecasting.ipynb
```

**Option 2 — Script:**
```bash
python src/model.py
```


## 🧰 Tech Stack

`Python` · `Pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `Matplotlib` · `Seaborn` · `Jupyter`