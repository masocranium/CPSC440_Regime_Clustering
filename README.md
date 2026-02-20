# CPSC 440 — Regime Clustering & Macro Factor Investing

A replication and comparative enhancement of **Oliveira & Sandfelder (2025)**
for CPSC 440 (Machine Learning).

The project detects macroeconomic regimes from the **FRED-MD** dataset
(127 monthly macro variables, 1959–2023) and uses those regimes to build
a regime-conditioned asset-allocation strategy on a **10-sector ETF** portfolio.

---

## Project Contribution

> *Comparative Analysis of Feature Engineering for Regime Detection*

| Component | Paper Baseline | This Project |
|---|---|---|
| Feature Engineering | Standard PCA (61 components) | **Sparse PCA** (interpretable) + **Denoising Autoencoder** (non-linear) |
| Clustering | K-Means (5 clusters) | **GMM with AIC/BIC selection** (probabilistic assignments) |
| Supervised Learning | Ridge Regression | **Elastic Net** + **Regime-Specific Random Forests** |
| Evaluation | Sharpe, Sortino, MDD | Same metrics, cross-method comparison |

---

## Repository Structure

```
CPSC440_Regime_Clustering/
├── data/
│   ├── raw/               # Raw FRED-MD CSV + ETF price data (not committed)
│   └── processed/         # Parquet files produced by notebooks (not committed)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_clustering.ipynb
│   ├── 04_supervised_learning.ipynb
│   └── 05_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── fred_md.py     # FRED-MD loading & stationarity transforms
│   │   └── etf.py         # 10-sector ETF return loading
│   ├── features/
│   │   ├── pca.py         # Standard PCA (baseline)
│   │   ├── sparse_pca.py  # Sparse PCA with l1 penalty
│   │   └── autoencoder.py # Denoising Autoencoder (PyTorch)
│   ├── models/
│   │   ├── clustering.py  # K-Means + GMM with AIC/BIC selection
│   │   └── regression.py  # Ridge, Elastic Net, Regime Random Forests
│   └── evaluation/
│       └── metrics.py     # Sharpe, Sortino, Max Drawdown, Calmar
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_evaluation.py
├── conftest.py
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Install PyTorch for the Autoencoder module
pip install torch

# 3. Run tests
pytest tests/ -v

# 4. Launch notebooks
jupyter notebook notebooks/
```

Run the notebooks in order (01 → 05).  Each notebook saves intermediate
results to `data/processed/` as Parquet files for the next step.

---

## Data Sources

| Dataset | Source | Notes |
|---|---|---|
| FRED-MD | [St. Louis Fed](https://research.stlouisfed.org/econ/mccracken/fred-databases/) | 127 monthly macro variables |
| Sector ETFs | Yahoo Finance / your broker | XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY |

Place the ETF adjusted-price CSV at `data/raw/etf_prices.csv` with ticker
columns and a date index before running notebook 01.

---

## Evaluation Metrics

All strategies are evaluated over the **out-of-sample** walk-forward period
using:

* **Sharpe Ratio** — annualised excess return per unit of total volatility
* **Sortino Ratio** — annualised excess return per unit of *downside* volatility
* **Maximum Drawdown** — largest peak-to-trough equity decline
* **Calmar Ratio** — annualised return divided by maximum drawdown

---

## References

* Oliveira, R., & Sandfelder, J. (2025). *Macroeconomic Regime Detection and
  Asset Allocation with Machine Learning*. (Working paper)
* McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for
  macroeconomic research. *Journal of Business & Economic Statistics*, 34(4).
* Zou, H., Hastie, T., & Tibshirani, R. (2006). Sparse principal component
  analysis. *Journal of Computational and Graphical Statistics*, 15(2).