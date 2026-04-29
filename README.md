# CPSC440_Regime_Clustering

# Uncovering the Shape of the Economy: A Comparative Analysis of Manifold Learning and Regime Detection

## 1. Project Overview

This project benchmarks **twelve** distinct dimensionality reduction and clustering paradigms—ranging from linear statistical models to deep generative manifolds—to determine the optimal geometric representation of the macroeconomic cycle. 

Unlike traditional financial studies that optimize for downstream trading performance (e.g., Sharpe Ratio), this study evaluates **Representational Quality** directly. We utilize the **FRED-MD** dataset (1959–2023, ~127 macroeconomic indicators) and validate learned regimes against multiple independent ground truths: NBER recession dates, OECD Composite Leading Indicators, and statistical structural break tests.

### 1.1 Research Question

> *Which class of manifold learning best preserves the intrinsic geometric structure of the macroeconomic cycle, and do the resulting regime labels align with independently-validated economic turning points?*

### 1.2 Key Contributions & Final Findings

1. **A Principled Benchmark:** A systematic comparison of 13 model variants (spanning 9 paradigms) on the exact same FRED-MD feature space. 
2. **The Geometry Winner:** The linear **FA+HMM** architecture is the overall headline winner among unsupervised models, achieving the best NBER turning-point F1 (0.340) and multi-class ARI (0.356). For unbiased OECD turning points, **VAE+HMM** leads with an F1 of 0.240.
3. **Structured Deep Ablation:** A step-by-step ablation over deep architectures reveals that **KL regularisation** (not stage decoupling or Markov smoothing) drives the clustering gains in deep latents. Adding an HMM over-smooths deep encoders, but significantly improves linear preprocessors. 
4. **Supervised vs. Unsupervised (Housing vs. Labor):** Post-hoc analysis reveals a geometric divide. Unsupervised models overwhelmingly converge on **Housing** variables (identifying structural shifts that *lead* the cycle), while supervised models (LDA, QDA) converge on **Labor** variables (which merely *coincide* with NBER labels).

---

## 2. Data Engineering Pipeline

We utilize the **FRED-MD** monthly database maintained by McCracken & Ng (2016). The raw data is non-stationary and unsuitable for manifold learning. The engineering pipeline transforms this into a coherent feature space.

**Data Source:** `https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv`

### 2.1 Transformation & Stationarity

The first row of the FRED-MD CSV contains transformation codes (tcodes 1–7). Raw series are transformed into stationary features:

| tcode | Transformation | Example Use | Obs. Lost |
|-------|---------------|-------------|-----------|
| 1 | No transformation | Sentiment indices | 0 |
| 2 | First difference | Interest rates | 1 |
| 3 | Second difference | — | 2 |
| 4 | Log | — | 0 |
| 5 | Log first difference | GDP growth, employment | 1 |
| 6 | Log second difference | CPI inflation | 2 |
| 7 | First diff of percent change | — | 2 |

**Code Artifact:** `src/data_loader.py` applies these transformations and performs **Augmented Dickey-Fuller (ADF)** tests to confirm stationarity (p < 0.05).

### 2.2 Missing Data & Outlier Handling

1. **Drop known problematic series:** `ACOGNO` and `NONBORRES` (extreme crisis-era outliers).
2. **Forward-fill** gaps up to 2 months.
3. **Drop columns** with > 5% missing values; drop remaining rows with any NaN.
4. **Z-score normalization:** Each series is standardized to zero mean and unit variance.
5. **Winsorization** at ±5 standard deviations to limit outlier influence.
6. **Dimensionality Reduction Default:** PCA projection retaining 95% variance (~61 components) for non-deep models.

---

## 3. The Model Hierarchy

We evaluate models representing increasing levels of geometric complexity, all operating on the same preprocessed feature space. 

### 3.1 Model Comparison Matrix

The models span a **{linear, nonlinear} × {static, temporal, density-based, generative}** design space:

| # | Model | DR Method | Clustering | Type | Final Verdict |
|---|---|---|---|---|---|
| 1 | **PCA + K-Means** | PCA | K-Means | Linear / Static | Strong baseline, but prone to temporal flickering. |
| 2 | **PCA + GMM** | PCA | GMM | Linear / Soft-Static | Underperforms VAE+GMM on structural breaks. |
| 3 | **LDA + K-Means** | Fisher's LDA | K-Means | Supervised Ceiling | Converges heavily on Labor indicators. |
| 4 | **QDA + K-Means** | QDA projection | K-Means | Supervised Ceiling | Similar to LDA, overfits to coincident indicators. |
| 5 | **Gaussian HMM** | PCA | Hidden Markov | Linear / Temporal | Highest non-degenerate silhouette score; best break alignment. |
| 6 | **FA + HMM** | Factor Analysis | Hidden Markov | Linear / Latent | **Best overall NBER F1 & ARI.** Isolates low-rank signal. |
| 7 | **Kernel PCA + KM** | Kernel PCA (RBF/poly) | K-Means | Nonlinear / Static | Outperformed by deep probabilistic methods. |
| 8 | **SC-HMM** | Laplacian Eigenmaps | Spectral | Nonlinear / Temporal | Mis-times structural breaks significantly (193 mo. Hausdorff). |
| 9 | **Diffusion Map + KM**| Diffusion Map | K-Means | Nonlinear / Multi-step | Collapses into a degenerate single cluster. |
| 10 | **AE + GMM** | Autoencoder | GMM | Deep-Det. / Static | Struggles without a structured prior; negative ARI. |
| 11 | **AE + HMM** | Autoencoder | Gaussian HMM | Deep-Det. / Temporal | HMM over-smooths the already-smooth AE latent. |
| 12 | **VAE + GMM** | VAE (Gaussian) | GMM | Deep-Prob. / Static | **Strongest static model.** KL regularisation drives the gains. |
| 13 | **VAE + HMM** | VAE (Gaussian) | Gaussian HMM | Deep-Prob. / Temporal | **Best unbiased OECD F1.** Detects turning points via rates. |
| 14 | **Mixture VAE** | VaDE | End-to-End | Deep / Generative | Collapses onto the prior during joint optimization. |

### 3.2 Key Architectural Takeaways

* **The Power of Decoupling & Regularisation:** End-to-end joint training (Mixture VAE) proved unstable, but freezing a KL-regularised encoder and clustering downstream (VAE+GMM) yielded massive performance leaps. The isotropic prior makes the latent space cluster-friendly.
* **Markov Priors:** The HMM helps noisy linear preprocessors (like PCA and Factor Analysis) by smoothing out flickering, but it actively hurts deep encoders by over-smoothing latents that already carry reconstruction-driven persistence, resulting in bloated 20+ month regime durations.

---

## 4. Evaluation Framework & Final Results

We evaluate three complementary dimensions: **manifold geometry quality**, **cluster validity**, and **economic concordance**.

### 4.1 Ground Truth Sources

| Ground Truth | Source | Nature |
|-------------|--------|--------|
| **NBER Recession Dates** | NBER Dating Committee (`USREC`) | Labelled, retrospective binary. |
| **OECD CLI** | OECD Composite Leading Indicators | Unbiased leading indicator turning points. |
| **Structural Breaks** | PELT & Bai-Perron on leading PCs | Unbiased, model-free change points. |

### 4.2 Final Headline Results (vs. NBER)

The table below outlines the primary empirical results of the benchmark.

| Model | Trust $T(10)$ | Cont $C(10)$ | Silhouette | ARI vs NBER | TP F1 | H-P Conc. |
|---|---|---|---|---|---|---|
| PCA + K-Means | 0.999 | 1.000 | 0.088 | 0.161 | 0.185 | 0.719 |
| PCA + GMM | 0.994 | 0.997 | 0.039 | 0.195 | 0.190 | 0.835 |
| *LDA + K-Means (Sup)* | *0.561* | *0.649* | *0.736* | *0.864* | *0.750* | *0.975* |
| *QDA + K-Means (Sup)* | *0.573* | *0.656* | *0.905* | *0.247* | *0.545* | *0.950* |
| Gaussian HMM | 0.994 | 0.997 | **0.251** | 0.326 | 0.209 | 0.842 |
| **FA + HMM** | 0.943 | **0.971** | 0.232 | **0.356** | **0.340** | 0.835 |
| Kernel PCA + KM | 0.807 | 0.885 | 0.249 | 0.331 | 0.235 | 0.817 |
| SC-HMM | 0.767 | 0.862 | 0.176 | 0.063 | 0.091 | 0.645 |
| Diffusion Map + KM | 0.708 | 0.769 | *0.993 (deg)* | 0.014 | 0.000 | 0.870 |
| Mixture VAE (VaDE) | 0.913 | 0.937 | -0.153 | -0.115 | 0.033 | 0.315 |
| AE + GMM | 0.943 | 0.945 | 0.058 | -0.039 | 0.115 | 0.395 |
| AE + HMM | 0.945 | 0.949 | 0.105 | 0.016 | 0.105 | 0.570 |
| **VAE + GMM** | 0.957 | 0.966 | 0.199 | 0.335 | 0.231 | **0.846** |
| VAE + HMM | 0.954 | 0.962 | 0.085 | -0.001 | 0.190 | 0.523 |

*(Note: LDA and QDA metrics are structurally optimistic as they ingest NBER labels during training).*

---

## 5. Post-Hoc Regime Characterisation & Interpretability

To determine what models *implicitly* define as a regime, cluster labels were projected back to the original 127-dimension FRED-MD feature space. 

* **The Housing Convergence:** 9 out of 13 unsupervised models independently isolated **Housing** features (e.g., `HOUST`, `PERMIT`) as their dominant top-20 discriminators. This shows that without labels, manifold models naturally lock onto the classic macroeconomic theory positing that "housing is the business cycle" (Leamer 2015). However, because these unsupervised models heavily weight the pre-2008 historical sample, it is worth noting that post-Great Financial Crisis structural shifts and local land-use policies may have severely weakened housing's predictive power going forward (Green 2021).
* **The Labor Coincidence:** Supervised ceilings (LDA, QDA) converged on **Labor** features (`MANEMP`, `USGOOD`). Because NBER dating relies heavily on payroll contractions, supervised models overfit to coincident indicators rather than true leading indicators. 
* **Model Specifics:** Mixture VAE degenerated into tracking pure Output (Industrial Production), resulting in negative ARI. VAE+HMM detected turning points effectively via interest-rate term structures (Rates).

---

## 6. Project Structure

```
CPSC440_Regime_Clustering/
├── configs/                     # YAML hyperparameter configurations
│   ├── baseline.yaml            # PCA+K-Means config
│   ├── fa_hmm.yaml              # FA+HMM config (Headline Winner)
│   ├── vae_gmm.yaml             # VAE+GMM config (Deep Ladder Winner)
│   └── ... (13 total configs)
├── src/
│   ├── data_loader.py           # FRED-MD download, tcode transforms, normalization
│   ├── models/                  # Implementation of all 13 model variants
│   ├── evaluation/
│   │   ├── manifold_metrics.py  # Trustworthiness, continuity, co-ranking
│   │   ├── cluster_metrics.py   # Silhouette, DBI, ARI, AMI, V-measure
│   │   └── econometric.py       # QPS, Harding-Pagan, structural breaks
│   └── visualization/           # Timeline strips, manifold plots, radar charts
├── notebooks/                   # EDA and evaluation dashboards
├── data/fred_md/                # Cached FRED-MD vintages
├── results/runs.db              # SQLite DB logging all seeds and SHA-256 hashes
└── README.md
```

## 7. Reproducibility 

We guarantee exact reproduction of all reported metrics. Every run records a SHA-256 hash of both the post-preprocessing feature matrix and the configuration parameters in `results/runs.db`.

1. **Environment Setup:** Install dependencies from `requirements.txt`.
2. **Data Processing:** Run `src/data_loader.py` to process the cached FRED-MD dataset.
3. **Model Execution:** Use the CLI to trigger seed sweeps. Every `random_state` field in the YAML configs is recursively overridden by the sweep mechanism.
4. **End-to-End Pipeline:** Consult `PIPELINE.md` for specific commands to replicate the exact ablation studies and generate the plots.

---

## 8. Dependencies

```text
numpy, scipy, pandas, scikit-learn
hmmlearn           # Gaussian HMM
torch              # Mixture VAE & AE/VAE networks
ruptures           # PELT & Bai-Perron structural break detection
pyDRMetrics        # Co-ranking, trustworthiness, continuity
matplotlib, seaborn, plotly
```
