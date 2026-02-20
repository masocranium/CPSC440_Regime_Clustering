# CPSC440_Regime_Clustering

# Uncovering the Shape of the Economy: A Comparative Analysis of Manifold Learning and Regime Detection

## 1. Project Overview

This project benchmarks four distinct dimensionality reduction and clustering paradigms—ranging from linear statistical models to deep generative manifolds—to determine the optimal geometric representation of the macroeconomic cycle.

Unlike traditional financial studies that optimize for trading profits (Sharpe Ratio), this study optimizes for **Representational Quality** and **Structural Stability**. We utilize the **FRED-MD** dataset (1959–2023) and validate learned regimes against statistical structural break tests (CUSUM/Explosiveness).

---

## 2. Data Engineering Pipeline

We utilize the **FRED-MD** monthly database (127 macroeconomic indicators). The raw data is non-stationary and unsuitable for manifold learning. The engineering pipeline transforms this into a coherent feature space.

### 2.1 Transformation & Stationarity

Raw series  are transformed into stationary features  using the specific -codes outlined by McCracken & Ng (FRED-MD: A Monthly Database for Macroeconomic Research):

1. **No Transformation:** (e.g., Sentiment indices)
2. **First Difference:**  (e.g., Interest rates)
3. **Second Difference:** 
4. **Log:** 
5. **Log Difference:**  (e.g., GDP Growth)
6. **Second Log Difference:**  (e.g., CPI Inflation)

**Code Artifact:** `src/data_loader.py` applies these transformations and performs **Augmented Dickey-Fuller (ADF)** tests to confirm stationarity ().

### 2.2 Feature Hashing (SQL Integration)

To ensure reproducibility, every unique combination of features and transformations is serialized.

* **Process:** The sorted list of features + transformation codes is hashed (SHA-256).
* **Storage:** `[RegimeModeling].[FeatureSets]`
* **Benefit:** Allows us to compare Model A vs. Model B on the *exact* same data snapshot.

---

## 3. Model Optimization & Database Schema

We evaluate a hierarchy of four models, representing increasing levels of geometric complexity. All training metadata and weights are logged to a centralized SQL Server database.

### 3.1 The Model Hierarchy

| Model | Type | Dimensionality Reduction | Clustering Logic | Theoretical Basis |
| --- | --- | --- | --- | --- |
| **Baseline** | Static / Linear | PCA | K-Means | Euclidean Distance |
| **Gaussian HMM** | Dynamic / Linear | PCA | Hidden Markov | Probabilistic Sequencing |
| **Spectral HMM** | Dynamic / Non-Convex | Laplacian Eigenmaps | Spectral Clustering | Graph Theory (Zheng & Li) |
| **Mixture VAE** | Dynamic / Deep | Non-Linear Encoder | Var. Inference | Manifold Learning (Nie et al.) |

### 3.2 Optimization Loop

For every model run, the following process occurs:

1. **Config Loading:** Hyperparameters (e.g., `n_states=5`, `beta_kl=1.5`) are loaded from `configs/*.yaml`.
2. **Training:**
* **HMMs:** Trained via Baum-Welch (EM) to maximize Log-Likelihood.
* **VAE:** Trained via Adam Optimizer to maximize the Evidence Lower Bound (ELBO) with Temporal Regularization ().


3. **Result Persistence:**
* **Run Metadata:** Stored in `[RegimeModeling].[Runs]`.
* **Model Specifics:**
* VAE Losses (KL, Recon, State)  `[Results_MixtureVAE]`
* EigenGaps  `[Results_SpectralHMM]`
* Transition Matrices  `[Results_GaussianHMM]`





---

## 4. Evaluation Outputs (The "Science")

Since we do not backtest for profit, we evaluate the **geometric validity** of the learned regimes.

### 4.1 Geometric Metrics (Manifold Quality)

Drawing from *Ghojogh et al. (2023)*, we assess how well the low-dimensional embeddings () preserve the topology of the high-dimensional macro economy ().

* **Trustworthiness ():** Measures if the projection introduces "fake" neighbors (points that appear close in latent space but are far in real economic space).
* *Goal:* High Trustworthiness ensures we don't hallucinate economic similarities.


* **Continuity ():** Measures if the projection breaks the manifold (points close in real space become far in latent space).
* *Goal:* High Continuity ensures we don't artificially fracture a single economic cycle into two.



### 4.2 Cluster Quality Metrics

* **Silhouette Coefficient:** Measures how distinct the identified regimes are.
* **Davies-Bouldin Index:** Ratio of within-cluster scatter to between-cluster separation (Lower is better).

### 4.3 Validation against Structural Breaks (De Prado)

We treat statistical structural breaks as the "Ground Truth."

* **Method:** We run **Explosiveness Tests (SADF)** and **CUSUM Filters** on the raw S&P 500 and Industrial Production series.
* **Metric:** **Concordance Score.**
* *Definition:* What % of the VAE's regime switches align with a statistically significant structural break (at )?
* *Hypothesis:* The **Mixture VAE** should have a higher Concordance Score than K-Means, as it is robust to Gaussian noise but sensitive to non-linear shifts.



---

## 5. Visualizations for Reporting

The final report will utilize the following generated plots:

1. **The "Manifold" Plot:**
* *Technique:* t-SNE or UMAP projection of the VAE Latent Space ().
* *Color:* Points colored by Regime (0-4).
* *Insight:* Demonstrates if the economy evolves on a "loop" (cycle) or a fragmented set of clusters.


2. **The "Regime Timeline" Strip:**
* *X-Axis:* Time (1959–2023).
* *Y-Axis:* Regime Probability.
* *Overlay:* NBER Recession Shading.
* *Insight:* Visualizes "Flickering" (noise) in K-Means vs. "Persistence" (stability) in HMM/VAE.


3. **The "Regime Radar" (Interpretability):**
* *Technique:* Radar chart showing average standardized values of Inflation, Unemployment, GDP, and Rates for each regime.
* *Insight:* Allows us to label Regime 0 as "Stagflation" and Regime 1 as "Goldilocks Growth."
