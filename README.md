# Weekly U.S. Gasoline Price Forecasting: A Comparison of ML Models

Do complex models beat simple ones at forecasting weekly U.S. gasoline prices? We benchmarked 14 models (naive baseline, linear/ridge/lasso, random forest, XGBoost, MLP, LSTM, GRU) on 30 years of EIA retail price data, then stress-tested them on price shocks, individual U.S. regions and post-2021 data.

**Short answer: no.** A plain linear regression on lagged prices was the best model, and most of the neural networks and tree ensembles did worse than just predicting last week's price.

*Course project for CSCI 567 (Machine Learning) at USC. Team: Simou Chen, Khalid Ali, Mario Prado, Jasper Fan-Chiang.*

## Key results

Test set = last 15% of weeks (203 weeks, chronological split, no shuffling). Target is next week's all-grades price in $/gallon.

| Model (1-week horizon) | Test RMSE | Test MAPE |
|---|---|---|
| **Linear Regression** | **0.041** | **1.18%** |
| Lasso Regression | 0.054 | 1.78% |
| Naive baseline (last week's price) | 0.077 | 2.28% |
| XGBoost | 0.077 | 2.36% |
| LSTM / GRU (best of 5 configs) | 0.092 | 2.91% |
| Random Forest | 0.107 | 3.51% |
| Ridge Regression | 0.112 | 4.13% |
| MLP (best of 3 sizes) | 0.136 | 4.30% |

What the analyses showed:

- **Linear regression beats the naive baseline by about 46% in RMSE.** XGBoost only ties it, and the deep models and random forest are worse.
- **Feature engineering matters.** Adding rolling-window, price-change and other-fuel-grade features to plain lagged prices cut linear regression's RMSE from 0.067 to 0.041.
- **Robustness to price shocks.** Linear regression's error barely changed between stable weeks (0.041) and high-volatility weeks (0.039). The naive baseline's error nearly doubled (0.062 to 0.114), and the LSTM/GRU models' error rose by 57-86%. See the heatmap below.
- **Cross-region transfer.** Using a national linear regression instead of a region-specific one changed RMSE by less than 4% in four of the five PADD regions. The West Coast was the exception: linear regression's error rose 6% and XGBoost's rose 28%.
- **Concept drift.** An LSTM trained on 1995-2021 data had RMSE 0.112 on 2022-2026; retraining on recent data brought it to 0.095.
- **What drives predictions.** Permutation importance shows lagged prices (the target's own and other fuel grades') dominate every model family, while month and week-of-year features contribute under 1%.

![RMSE by model and market regime](outputs/sec2/heatmap_model_event.png)

**Limitations.** The 4-week-ahead horizon was only run for 5 models (random forest, XGBoost, ridge, LSTM, large MLP), so those results aren't a full comparison. The concept-drift test used an LSTM only. Neural networks were not exhaustively tuned, so this shows they were not worth the extra complexity here, not that they can't work.

## What's in this repo

| Path | Contents |
|---|---|
| `notebooks/01-05` | Data cleaning and EDA, baseline and linear models, tree models, neural nets (Colab), full model comparison |
| `notebooks/06, 06b, 07` | Extended analyses: regional, geopolitical events (Katrina, 2008, 2014-16 oil crash, COVID-19), concept drift, residual diagnostics, feature importance, cross-region transfer |
| `src/` | Data loading, feature engineering and evaluation helpers |
| `data/raw/`, `data/cleaned/` | EIA source data and the processed train/val/test splits |
| `results/` | Saved metrics and predictions for every model (JSON) |
| `outputs/sec1-4/` | Figures and tables from notebook 07 |
| `report/` | Draft results section |
| `docs/PLAN.md` | Original project plan |

## Running it

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook   # run 01 -> 02 -> 03 -> 05 -> 06
```

Notebooks 04, 06b and 07 train neural networks and are set up for Google Colab with a GPU. Each one lists the files to upload at the top. Locally, XGBoost needs OpenMP on macOS (`brew install libomp`).

## Data

U.S. retail gasoline prices from the U.S. Energy Information Administration (national weekly series 1995-2021 via Kaggle, plus EIA national and PADD regional series updated through April 2026).
