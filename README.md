# CPSC440_Regime_Clustering

# Uncovering the Shape of the Economy: A Comparative Analysis of Manifold Learning and Regime Detection

## 1. Project Overview

This project benchmarks **twelve** distinct dimensionality reduction and clustering paradigms—ranging from linear statistical models to deep generative manifolds—to determine the optimal geometric representation of the macroeconomic cycle.

Unlike traditional financial studies that optimize for trading profits (Sharpe Ratio), this study optimizes for **Representational Quality** and **Structural Stability**. We utilize the **FRED-MD** dataset (1959–2023, 127 macroeconomic indicators) and validate learned regimes against multiple independent ground truths: NBER recession dates, OECD Composite Leading Indicators, and statistical structural break tests.

### 1.1 Research Question

> *Which class of manifold learning best preserves the intrinsic geometric structure of the macroeconomic cycle, and do the resulting regime labels align with independently-validated economic turning points?*

### 1.2 Key Contributions

1. A systematic comparison of **{linear, nonlinear} × {static, temporal, density-based, generative}** clustering paradigms — including a **supervised baseline (LDA)** — applied to the same FRED-MD feature space.
2. A **multi-layered evaluation framework** combining manifold quality metrics (trustworthiness, continuity, co-ranking), clustering validity indices (ARI, AMI, V-measure), and econometric concordance measures (QPS, Harding-Pagan) — evaluated against **three independent ground truths**.
3. Novel application of **UMAP + HDBSCAN** and **Kernel PCA** to macroeconomic regime detection on FRED-MD.
4. A **supervised vs. unsupervised ablation**: LDA (which uses NBER labels during projection) serves as an upper bound on what linear methods can achieve — if unsupervised models approach LDA's concordance, that is strong evidence they capture real economic structure without labels.

---

## 2. Data Engineering Pipeline

We utilize the **FRED-MD** monthly database maintained by McCracken & Ng (2016). The raw data is non-stationary and unsuitable for manifold learning. The engineering pipeline transforms this into a coherent feature space.

**Data Source:** `https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv`

### 2.1 Transformation & Stationarity

The first row of the FRED-MD CSV contains transformation codes (tcodes 1–7). Raw series are transformed into stationary features using the codes outlined by McCracken & Ng:

| tcode | Transformation | Example Use | Obs. Lost |
|-------|---------------|-------------|-----------|
| 1 | No transformation | Sentiment indices | 0 |
| 2 | First difference: Δxₜ | Interest rates | 1 |
| 3 | Second difference: Δ²xₜ | — | 2 |
| 4 | Log: ln(xₜ) | — | 0 |
| 5 | Log first difference: Δln(xₜ) | GDP growth, employment | 1 |
| 6 | Log second difference: Δ²ln(xₜ) | CPI inflation | 2 |
| 7 | First difference of percent change | — | 2 |

**Code Artifact:** `src/data_loader.py` applies these transformations and performs **Augmented Dickey-Fuller (ADF)** tests to confirm stationarity (p < 0.05).

### 2.2 Missing Data & Outlier Handling

1. **Drop known problematic series:** `ACOGNO` and `NONBORRES` (extreme values during the financial crisis).
2. **Forward-fill** gaps up to 2 months.
3. **Drop columns** with > 5% missing values; drop remaining rows with any NaN.
4. **Z-score normalization:** Each series is standardized to zero mean and unit variance (critical — FRED-MD series span wildly different scales).
5. **Winsorization** at ±5 standard deviations to limit outlier influence on distance-based methods.

### 2.3 Feature Hashing (SQL Integration)

To ensure reproducibility, every unique combination of features and transformations is serialized.

- **Process:** The sorted list of features + transformation codes is hashed (SHA-256).
- **Storage:** `[RegimeModeling].[FeatureSets]`
- **Benefit:** Allows us to compare Model A vs. Model B on the *exact* same data snapshot.

---

## 3. The Model Hierarchy

We evaluate twelve models representing increasing levels of geometric complexity. All models operate on the same preprocessed FRED-MD feature space.

### 3.1 Model Comparison Matrix

The models span a **{linear, nonlinear} × {static, temporal, density-based, generative} × {supervised, unsupervised}** design space:

| #   | Model                      | DR Method                 | Clustering            | Type                           | Supervision                  | Theoretical Basis                                  |
| --- | -------------------------- | ------------------------- | --------------------- | ------------------------------ | ---------------------------- | -------------------------------------------------- |
| 1   | **Baseline**               | PCA                       | K-Means               | Linear / Static                | Unsupervised                 | Euclidean distance, variance maximization          |
| 2   | **PCA + GMM**              | PCA                       | Gaussian Mixture      | Linear / Soft-Static           | Unsupervised                 | Probabilistic density, BIC model selection         |
| 3   | **LDA + K-Means**          | Fisher's LDA              | K-Means               | Linear / Static                | **Supervised** (NBER labels) | Between-class / within-class scatter maximization  |
| 4   | **QDA + K-Means**          | QDA projection            | K-Means               | Linear / Static                | **Supervised** (NBER labels) | Per-class quadratic discriminants, regularized     |
| 5   | **Gaussian HMM**           | PCA                       | Hidden Markov         | Linear / Temporal              | Unsupervised                 | Probabilistic sequencing (Baum-Welch)              |
| 6   | **Kernel PCA + K-Means**   | Kernel PCA (RBF / poly)   | K-Means               | Nonlinear / Static (1-step)    | Unsupervised                 | RKHS feature maps, kernel trick                    |
| 7   | **SC-HMM**                 | Laplacian Eigenmaps       | Spectral Clustering   | Nonlinear / Temporal (1-step)  | Unsupervised                 | Graph Laplacian, Zheng & Li (2021)                 |
| 8   | **Diffusion Map + K-Means**| Diffusion Map             | K-Means               | Nonlinear / Static (multi-step)| Unsupervised                 | Anisotropic Markov diffusion, Coifman & Lafon 2006 |
| 9   | **AE + GMM**               | Autoencoder (MLP)         | Gaussian Mixture      | Deep-Deterministic / Soft-Static | Unsupervised               | Nonlinear reconstruction + probabilistic density   |
| 10  | **AE + HMM**               | Autoencoder (MLP)         | Gaussian HMM          | Deep-Deterministic / Temporal  | Unsupervised                 | Nonlinear reconstruction + Baum-Welch sequencing   |
| 11  | **VAE + GMM**              | VAE (Gaussian prior)      | Gaussian Mixture      | Deep-Probabilistic / Soft-Static | Unsupervised               | ELBO manifold + probabilistic density              |
| 12  | **Mixture VAE**            | VAE (mixture prior, VaDE) | Variational Inference | Deep / Generative              | Unsupervised                 | Joint ELBO, manifold learning                      |
| 13  | **VAE + HMM**              | VAE (Gaussian prior)      | Gaussian HMM          | Deep-Probabilistic / Temporal  | Unsupervised                 | ELBO manifold + Baum-Welch sequencing              |

**Bonus (if time permits):**

| #   | Model              | DR Method | Clustering | Type                        |
| --- | ------------------ | --------- | ---------- | --------------------------- |
| 14  | **UMAP + HDBSCAN** | UMAP      | HDBSCAN    | Nonlinear / Density-based   |

### 3.2 Model Details

#### Model 1: PCA + K-Means (Baseline)
- **Purpose:** Establish the simplest possible baseline. Linear DR, hard clustering, no temporal structure.
- **Config:** PCA to 95% variance (~61 components per Oliveira et al. 2025), then K-Means with k ∈ {3, 4, 5, 6} selected via elbow + silhouette.
- **Expected weakness:** Regime "flickering" — no mechanism to enforce temporal persistence.

#### Model 2: PCA + GMM
- **Purpose:** Add soft (probabilistic) cluster assignments to the linear baseline, enabling regime probability distributions rather than hard labels.
- **Config:** Same PCA features. GMM with k selected via BIC/AIC. Full and diagonal covariance options.
- **Key advantage:** Outputs P(Regime_i | x_t), enabling direct QPS comparison against NBER. Oliveira et al. (2025) showed GMM provides high-confidence, nearly deterministic regime classifications that align well with NBER recession periods.
- **Comparison point:** Oliveira et al. compared modified K-Means vs. GMM on FRED-MD and found K-Means produces smoother probability transitions while GMM gives near-binary assignments.

#### Model 3: LDA + K-Means (Supervised Baseline)
- **Purpose:** Establish a **supervised upper bound** on linear dimensionality reduction. LDA uses NBER recession/expansion labels during the projection step to find directions that maximally separate known economic states. If unsupervised models approach LDA's concordance scores, that is strong evidence they discover real economic structure without labels.
- **Algorithm:** Fisher's Linear Discriminant Analysis maximizes the ratio of between-class scatter to within-class scatter: argmax_w (w^T S_B w) / (w^T S_W w), where S_B and S_W are the between-class and within-class scatter matrices computed using NBER labels.
- **Config — Binary (2-class):** Use NBER `USREC` binary labels (recession=1, expansion=0). This yields a single discriminant direction (K-1 = 1 dimension). Threshold the 1D projection or apply K-Means with k=2 in discriminant space.
- **Config — Multi-class:** To detect more than 2 regimes, construct richer labels by combining NBER recession dates with auxiliary indicators (e.g., high-inflation periods from CPI > threshold, or manually labeled "stagflation" / "overheating" periods). With C classes, LDA produces C-1 discriminant directions. Apply K-Means with k ∈ {3, 4, 5, 6} in the (C-1)-dimensional discriminant space.
- **Circularity safeguard:** Since LDA uses NBER labels for projection, evaluating ARI against NBER on the same data is circular. **Mitigations:**
  1. **Temporal cross-validation:** Train LDA on data before 2000, project and cluster 2000–2023. Report in-sample and out-of-sample metrics separately.
  2. **Evaluate against independent ground truths:** OECD CLI turning points and structural break tests are not used during LDA training, so concordance against these remains unbiased.
  3. **Report LDA's NBER ARI as a ceiling**, not a fair comparison — the real test is whether unsupervised models close the gap against OECD/structural break concordance.
- **Implementation:** `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` with `solver='svd'` (handles collinear features without regularization). Combine with `KMeans` on the transformed space.

#### Model 4: Gaussian HMM
- **Purpose:** Introduce temporal dynamics. The Markov property enforces regime persistence — the regime at time t depends on time t-1, not just the features.
- **Config:** PCA-reduced features → hmmlearn GaussianHMM. Trained via Baum-Welch (EM). States ∈ {2, 3, 4, 5}.
- **Outputs:** Posterior state probabilities, transition matrix P, conditional means/covariances per regime.
- **Key advantage:** Natural regime persistence — transitions are governed by learned transition probabilities, eliminating the flickering problem.

#### Model 5: Kernel PCA + K-Means
- **Purpose:** Test whether nonlinear dimensionality reduction (without temporal structure) captures regime geometry that linear PCA misses.
- **Config:** Kernel PCA with RBF kernel. Bandwidth σ² selected via the **median heuristic** (σ² = median of pairwise squared distances), then refined via grid search optimizing trustworthiness. Embed to d ∈ {5, 10, 15} components, then K-Means.
- **Theoretical basis:** Kutateladze (2022, *Intl. J. Forecasting*) applied Kernel PCA directly to FRED-MD and found RBF and sigmoid kernels outperformed linear PCA in ~95% of cases at medium/long horizons. Key property: as γ → 0, Kernel PCA converges to linear PCA, making it a strict generalization.
- **Kernel selection:** Test RBF, polynomial (degree 2, 3), and sigmoid. Select via trustworthiness metric.

#### Model 6: SC-HMM (Spectral Clustering Hidden Markov Model)
- **Purpose:** Non-parametric regime detection that does not assume Gaussian conditional distributions. Combines spectral graph theory with Markov dynamics.
- **Algorithm (Zheng & Li 2021):**
  1. Construct features from rolling windows of the time series (local mean, variance, skewness, kurtosis, left/right statistics — 9 features per window length, using l=5 and l=13).
  2. Compute pairwise similarity matrix W using Gaussian RBF kernel with **local scaling** (Zelnik-Manor & Perona 2004): σᵢ = d(xᵢ, x_K) where K ≈ 7.
  3. Compute random-walk graph Laplacian: L_rw = I - D⁻¹W.
  4. Extract first K eigenvectors of L_rw; cluster rows via K-Means → regime labels.
  5. Estimate transition probabilities by counting transitions; estimate conditional μ, σ per regime.
- **Critical adaptation for FRED-MD:** The original SC-HMM was designed for univariate returns. Applying spectral clustering to 127 raw features will fail due to **distance concentration** in high dimensions (all pairwise distances become nearly equal). **Solution:** Apply PCA to 10–20 components *before* computing the similarity matrix. Optionally add temporal weighting to similarity: W_ij *= exp(-(tᵢ - tⱼ)² / 2τ²).
- **Key advantage:** Distribution-free — does not assume normality under each regime.

#### Model 7: Mixture VAE (Variational Autoencoder with Mixture Prior)
- **Purpose:** Learn a nonlinear latent manifold where regime structure emerges from the generative model. The deepest model in the hierarchy.
- **Architecture:**
  - **Encoder:** FRED-MD features (PCA-reduced to ~60 dims) → FC layers → latent z ∈ ℝ^d (d ∈ {2, 5, 10}).
  - **Decoder:** z → reconstructed features.
  - **Prior:** Mixture of K Gaussians (one per regime) — the VaDE framework (Jiang et al. 2017).
  - **Loss:** ELBO = Reconstruction Loss + β · KL Divergence + Temporal Regularization (λ · ||z_t - z_{t-1}||²).
- **Training:** Adam optimizer, β-annealing schedule (warm-up KL weight from 0 → β over first 50 epochs), batch size 64, ~200 epochs.
- **Outputs:** Latent embeddings z_t, regime posterior probabilities, generation/interpolation capability.
- **Risk mitigation:** Posterior collapse is the main failure mode. Mitigations: β-annealing, skip connections, monitoring KL per component. If VaDE proves unstable, fall back to a standard VAE + GMM on the latent space.

#### Model 8: Diffusion Map + K-Means
- **Purpose:** Fill the "nonlinear, multi-step graph" cell of the taxonomy. Kernel PCA captures the 1-step RKHS view; SC-HMM captures the 1-step graph Laplacian view; diffusion maps capture the *multi-step* connectivity structure by raising the Markov transition matrix to a power.
- **Algorithm (Coifman & Lafon 2006):**
  1. Build an RBF similarity matrix K with a median-heuristic bandwidth ε.
  2. Apply anisotropy correction K_α = D_K^{-α} K D_K^{-α}; α=1 → Laplace-Beltrami, α=0.5 → Fokker-Planck, α=0 → graph Laplacian.
  3. Normalize to a random-walk transition matrix P = D_α^{-1} K_α.
  4. Eigendecompose via the symmetric conjugate P_sym = D_α^{-1/2} K_α D_α^{-1/2}; diffusion coordinates are Ψ_t(x_i) = λ_i^t · ψ_i (trivial eigenvector dropped).
  5. K-Means on Ψ_t gives regime labels.
- **Config (`configs/diffusion_map.yaml`):** `n_components_list: [5, 10, 15]`, `alpha: 1.0`, `t: 1`, `epsilon: null` (median heuristic), RBF K-Means over `k_range: [2..6]`. Short-regime filter merges runs shorter than 3 months.
- **Key advantage:** Diffusion distance is robust to local noise while respecting global manifold geometry — regimes connected through many intermediate states land close even if direct Euclidean distance is large.

#### Model 9: AE + GMM (Deep Deterministic Manifold + Soft Static Clustering)
- **Purpose:** Decouple the nonlinear feature-learning step from the clustering step. Unlike MixtureVAE (joint training, mixture prior), AE+GMM trains a deterministic autoencoder first, then fits a GMM with BIC-based model selection on the latent μ(x).
- **Architecture:** MLP encoder (`128 → 64 → latent_dim=10`) + mirrored decoder, MSE reconstruction. Optional `temporal_lambda · ||z_t − z_{t-1}||²` smoothness regularizer.
- **Clustering:** `sklearn.GaussianMixture` over `(covariance_type ∈ {diag, full, tied}, k ∈ [2..6])` with BIC selection (same fitter as `PCA+GMM` — the only change is the feature space).
- **Config (`configs/ae_gmm.yaml`):** Training 200 Adam epochs, batch_size 64, latent_dim 10. GMM uses `reg_covar=1e-4` and `init_params=kmeans`.

#### Model 10: AE + HMM (Deep Deterministic Manifold + Temporal Clustering)
- **Purpose:** The temporal counterpart to AE+GMM — nonlinear manifold learning via AE, followed by a Gaussian HMM on the latent with Dirichlet stickiness priors.
- **Pipeline:** Identical AE to Model 9 → `hmmlearn.GaussianHMM` (with `transmat_diag_prior=10`) selected by BIC over `(covariance_type, n_states)`.
- **Outputs:** Latent embedding, posterior state probabilities, transition matrix.
- **Config (`configs/ae_hmm.yaml`):** Training as Model 9; HMM `n_restarts=20`, `n_iter=2000`, `tolerance=1e-6`.

#### Model 11: VAE + GMM (Deep Probabilistic Manifold + Soft Static Clustering)
- **Purpose:** Same ablation axis as Models 9/10 but with a variational manifold (standard-Gaussian prior, β-annealed). Provides a clean contrast to MixtureVAE, which fuses manifold learning and clustering into a single ELBO.
- **Architecture:** MLP encoder outputs `(μ(x), log σ²(x))`; reparameterization `z = μ + σ · ε`; standard-Normal KL term with β-annealing (0 → β_max over `beta_warmup_epochs`).
- **Clustering:** GMM fitted on the posterior-mean latent μ(x) (not samples — using μ keeps the downstream clustering deterministic).
- **Config (`configs/vae_gmm.yaml`):** `latent_dim: 10`, `beta_max: 1.0`, `beta_warmup_epochs: 50`. GMM same as AE+GMM.

#### Model 12: VAE + HMM (Deep Probabilistic Manifold + Temporal Clustering)
- **Purpose:** Temporal counterpart to VAE+GMM. Contrasts MixtureVAE by isolating the VAE manifold from an HMM cluster head rather than co-training.
- **Pipeline:** Identical VAE to Model 11 → Gaussian HMM on μ(x) with stickiness priors and BIC selection over `(covariance_type, n_states)`.
- **Config (`configs/vae_hmm.yaml`):** VAE identical to Model 11; HMM identical to Model 10.

#### Model 13 (Bonus): UMAP + HDBSCAN
- **Purpose:** Density-based clustering that automatically determines the number of regimes and labels outlier months as "noise."
- **Config:** UMAP with `min_dist=0.0` (clustering-optimized), `n_neighbors=15`, `n_components=10`. Then HDBSCAN with `min_cluster_size=12` (12 months ≈ 1 year minimum regime duration).
- **Key advantage:** No preset k required. Noise labeling naturally identifies crisis/outlier periods. No published application to macro regime detection — **potential novel contribution**.

### 3.3 Optimization Loop

For every model run, the following process occurs:

1. **Config Loading:** Hyperparameters loaded from `configs/*.yaml`.
2. **Training:**
   - **K-Means, GMM:** Fitted via EM / Lloyd's algorithm.
   - **LDA:** Fitted via SVD on scatter matrices using NBER labels; K-Means on discriminant space.
   - **HMMs:** Trained via Baum-Welch (EM) to maximize Log-Likelihood.
   - **VAE:** Trained via Adam to maximize ELBO with temporal regularization.
   - **Spectral:** Eigenvector computation via `scipy.sparse.linalg.eigsh`.
3. **Result Persistence:**
   - Run metadata → `[RegimeModeling].[Runs]`
   - VAE losses (KL, Recon, State) → `[Results_MixtureVAE]`
   - Eigengaps → `[Results_SpectralHMM]`
   - Transition matrices → `[Results_GaussianHMM]`

---

## 4. Evaluation Framework

Since we do not backtest for profit, we evaluate three complementary dimensions: **manifold geometry quality**, **cluster validity**, and **economic concordance** against independent ground truths.

### 4.1 Ground Truth Sources

We validate against **three independent benchmarks**, each capturing different aspects of economic structure:

| Ground Truth | Source | FRED Series | Nature |
|-------------|--------|-------------|--------|
| **NBER Recession Dates** | NBER Business Cycle Dating Committee | `USREC` (monthly binary) | Official recession/expansion labels, retrospectively dated |
| **OECD CLI** | OECD Composite Leading Indicators | `USALOLITONOSTSAM` | Continuous leading indicator; turning points extracted via Bry-Boschan |
| **Structural Breaks** | Statistical tests on macro series | Computed from FRED-MD PCs | Model-free change points (Bai-Perron, PELT, CUSUM, SADF) |

### 4.2 Layer 1: Manifold Quality Metrics

These assess how well the low-dimensional embeddings preserve the topology of the high-dimensional macro feature space. Drawing from Ghojogh et al. (2023) and Lee & Verleysen (2009).

| Metric | What It Measures | Range | Interpretation |
|--------|-----------------|-------|----------------|
| **Trustworthiness T(k)** | Whether projected neighbors are true neighbors | [0, 1] | High T → no "hallucinated" economic similarities |
| **Continuity C(k)** | Whether true neighbors remain close in projection | [0, 1] | High C → no artificial fracturing of economic cycles |
| **Q_NX(K)** | Fraction of K-nearest neighbors preserved | [0, 1] | Co-ranking matrix aggregate |
| **R_NX(K)** | Q_NX rescaled so 0 = random, 1 = perfect | [0, 1] | Chance-corrected neighbor preservation |
| **LCMC** | Local Continuity Meta-Criterion | [-1, 1] | Q_NX(K) minus random baseline K/(N-1) |

**Implementation:** Use `pyDRMetrics` or `coranking` package. Compute metrics across k ∈ {5, 10, 15, 20, 30, 50}. Report curves, not just point estimates.

**Domain-specific manifold checks:**
- **Temporal smoothness:** mean(||y_t - y_{t+1}||) in embedding space. Lower = better preservation of temporal ordering.
- **Temporal autocorrelation:** Pearson correlation between y_t and y_{t+1} for each embedding dimension. Higher = smoother economic trajectories.
- **Recession clustering:** Silhouette score of NBER labels projected into the embedding space. Do recession months naturally cluster together even before explicit clustering?

### 4.3 Layer 2: Cluster Validity Metrics

#### Internal Metrics (no ground truth required)

| Metric | Function | Interpretation |
|--------|----------|----------------|
| **Silhouette Coefficient** | `sklearn.metrics.silhouette_score` | [-1, 1], higher = more distinct regimes |
| **Davies-Bouldin Index** | `sklearn.metrics.davies_bouldin_score` | [0, ∞), lower = better separation |
| **Calinski-Harabasz Index** | `sklearn.metrics.calinski_harabasz_score` | Higher = denser, well-separated clusters |

#### External Metrics (vs. NBER ground truth)

To compare model regime labels against NBER recession/expansion labels, we first binarize our multi-regime labels: map each regime to "recession-like" or "expansion-like" based on majority NBER overlap (or use the full multi-class comparison).

| Metric | Function | Properties |
|--------|----------|------------|
| **Adjusted Rand Index (ARI)** | `adjusted_rand_score` | Chance-corrected, permutation-invariant. **Primary metric.** |
| **Adjusted Mutual Information (AMI)** | `adjusted_mutual_info_score` | Information-theoretic, chance-corrected |
| **V-Measure** | `v_measure_score` | Decomposes into homogeneity (each cluster = one NBER class) and completeness (each NBER class = one cluster). Useful for diagnosing over-splitting vs. under-splitting. |
| **Fowlkes-Mallows Index** | `fowlkes_mallows_score` | Geometric mean of pairwise precision and recall |

### 4.4 Layer 3: Econometric Concordance

These metrics are standard in the business cycle dating literature and measure alignment between detected regimes and economic ground truth with temporal precision.

#### Quadratic Probability Score (QPS)

For models that output regime probabilities (GMM, HMM, VAE):

```
QPS = (2/T) Σ (p_t - R_t)²
```

where p_t = model's estimated recession probability, R_t = NBER binary indicator. Range: [0, 2]; 0 = perfect. Companion metric **Log Probability Score (LPS)** penalizes confident wrong predictions more severely.

#### Harding-Pagan Concordance Index

For hard regime labels:

```
CI = (1/T) Σ [S_x(t)·S_y(t) + (1-S_x(t))·(1-S_y(t))]
```

Fraction of time both series agree on the binary state (recession vs. expansion).

#### Turning Point Analysis

- Define windows of ±k months (k ∈ {1, 2, 3}) around each NBER peak/trough.
- Count: **Hits** (regime switch within window), **False Alarms** (switch outside any window), **Misses** (NBER turning point with no detected switch).
- Compute **precision**, **recall**, and **F1** for turning point detection.
- Average signed lead/lag: quantifies systematic early/late detection.

#### Regime Duration Analysis

- Compare distribution of detected regime durations against NBER baselines: avg. post-1945 recession ≈ 11 months, expansion ≈ 58 months.
- Check ergodic distribution: does the model's long-run recession frequency match the empirical ~14%?

### 4.5 Structural Break Validation

As a model-free validation layer, we detect structural breaks independently and measure concordance:

- **`ruptures` package:** Run PELT and Bai-Perron on the first 3–5 principal components of FRED-MD.
- **CUSUM test:** Cumulative sum of recursive residuals on key series (Industrial Production, S&P 500).
- **SADF/GSADF** (Phillips, Shi & Yu 2015): Explosive behavior detection — primarily useful for bubble-period validation.
- **Concordance metric:** Hausdorff distance and Rand index between detected break dates and model regime switches (`ruptures.metrics`).

### 4.6 Evaluation Summary Table

Each model receives a score across all three layers:

| Model                   | T(k) | C(k) | Silhouette | DBI | ARI vs NBER | QPS | Concordance | TP F1 |
| ----------------------- | ---- | ---- | ---------- | --- | ----------- | --- | ----------- | ----- |
| PCA + K-Means           | —    | —    | —          | —   | —           | N/A | —           | —     |
| PCA + GMM               | —    | —    | —          | —   | —           | —   | —           | —     |
| LDA + K-Means           | —    | —    | —          | —   | —*          | N/A | —           | —     |
| QDA + K-Means           | —    | —    | —          | —   | —*          | N/A | —           | —     |
| Gaussian HMM            | —    | —    | —          | —   | —           | —   | —           | —     |
| Kernel PCA + KM         | —    | —    | —          | —   | —           | N/A | —           | —     |
| SC-HMM                  | —    | —    | —          | —   | —           | N/A | —           | —     |
| Diffusion Map + K-Means | —    | —    | —          | —   | —           | N/A | —           | —     |
| AE + GMM                | —    | —    | —          | —   | —           | —   | —           | —     |
| AE + HMM                | —    | —    | —          | —   | —           | —   | —           | —     |
| VAE + GMM               | —    | —    | —          | —   | —           | —   | —           | —     |
| VAE + HMM               | —    | —    | —          | —   | —           | —   | —           | —     |
| Mixture VAE             | —    | —    | —          | —   | —           | —   | —           | —     |

\* LDA and QDA's ARI vs NBER are reported as a **supervised ceiling** (they use NBER labels during projection). Fair comparison uses OECD CLI and structural break concordance, plus out-of-sample temporal CV.

---

## 5. Visualizations

### 5.1 The "Manifold" Plot
- **Technique:** t-SNE or UMAP 2D projection of each model's latent space.
- **Color:** Points colored by detected regime (0–K).
- **Overlay:** NBER recession months marked with distinct marker shape.
- **Insight:** Does the economy evolve on a continuous "loop" (cycle) or fragment into disconnected clusters? Do NBER recession months cluster together in the learned geometry?

### 5.2 The "Regime Timeline" Strip
- **X-Axis:** Time (1959–2023).
- **Y-Axis:** Regime probability (for probabilistic models) or hard label.
- **Overlay:** NBER recession shading (gray bars).
- **Insight:** Visualizes "flickering" (noise) in K-Means vs. "persistence" (stability) in HMM/VAE. Side-by-side comparison across all models.

### 5.3 The "Regime Radar" (Interpretability)
- **Technique:** Radar chart showing average standardized values of key macro indicators within each regime: Inflation (CPIAUCSL), Unemployment (UNRATE), Industrial Production (INDPRO), Fed Funds Rate (FEDFUNDS), Consumer Sentiment (UMCSENT), S&P 500 (SP500).
- **Insight:** Enables economic labeling — e.g., Regime 0 = "Stagflation", Regime 1 = "Goldilocks Growth", Regime 2 = "Economic Difficulty."

### 5.4 Transition Probability Heatmaps
- **For:** HMM, SC-HMM, and transition matrices computed from other models.
- **Also:** Normalized transition matrix (given that a transition occurs) and network graph visualization (as in Oliveira et al. 2025, Figure 6).

### 5.5 Eigengap / Model Selection Plots
- Spectral eigengap plot for SC-HMM (number of regimes selection).
- BIC/AIC curves for GMM.
- ELBO convergence curves for VAE (with KL and reconstruction decomposition).

### 5.6 Trustworthiness / Continuity Curves
- Plot T(k) and C(k) across neighborhood sizes k ∈ {5, 10, ..., 50} for each DR method.
- Enables direct comparison of manifold quality across models.

---

## 6. Project Structure

```
CPSC440_Regime_Clustering/
├── configs/
│   ├── baseline.yaml
│   ├── gmm.yaml
│   ├── lda.yaml
│   ├── qda.yaml
│   ├── hmm.yaml
│   ├── kernel_pca.yaml
│   ├── spectral_hmm.yaml
│   ├── mixture_vae.yaml
│   ├── diffusion_map.yaml
│   ├── ae_gmm.yaml
│   ├── ae_hmm.yaml
│   ├── vae_gmm.yaml
│   ├── vae_hmm.yaml
│   └── umap_hdbscan.yaml
├── src/
│   ├── data_loader.py          # FRED-MD download, tcode transforms, normalization
│   ├── models/
│   │   ├── baseline_pca_kmeans.py
│   │   ├── pca_gmm.py
│   │   ├── lda_kmeans.py
│   │   ├── qda_kmeans.py
│   │   ├── gaussian_hmm.py
│   │   ├── kernel_pca_kmeans.py
│   │   ├── spectral_hmm.py
│   │   ├── mixture_vae.py
│   │   ├── diffusion_map_kmeans.py
│   │   ├── autoencoder.py         # shared AE embedder (AE+GMM / AE+HMM)
│   │   ├── ae_gmm.py
│   │   ├── ae_hmm.py
│   │   ├── vae.py                 # shared VAE embedder (VAE+GMM / VAE+HMM)
│   │   ├── vae_gmm.py
│   │   ├── vae_hmm.py
│   │   └── umap_hdbscan.py
│   ├── evaluation/
│   │   ├── manifold_metrics.py  # Trustworthiness, continuity, co-ranking
│   │   ├── cluster_metrics.py   # Silhouette, DBI, ARI, AMI, V-measure
│   │   ├── econometric.py       # QPS, LPS, Harding-Pagan, turning point analysis
│   │   └── structural_breaks.py # CUSUM, SADF, ruptures integration
│   └── visualization/
│       ├── manifold_plot.py
│       ├── regime_timeline.py
│       ├── regime_radar.py
│       └── transition_heatmap.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_comparison.ipynb
│   └── 03_evaluation_dashboard.ipynb
├── data/
│   └── fred_md/                 # Downloaded FRED-MD vintages
├── results/                     # Saved model outputs, metrics, plots
└── README.md
```

---

## 7. Implementation Schedule (4 Weeks)

| Week | Tasks | Deliverables |
|------|-------|-------------|
| **1** | Data pipeline (download, tcode, normalize, PCA). Implement Baseline (PCA+KM), PCA+GMM, and LDA+KM. Set up evaluation scaffold (ARI, silhouette). | Working data loader, 3 models, preliminary regime timelines |
| **2** | Implement Gaussian HMM and Kernel PCA + K-Means. Implement QPS, Harding-Pagan, turning point metrics. | 5 models running, econometric evaluation online |
| **3** | Implement SC-HMM (feature construction, similarity matrix, spectral clustering). Begin Mixture VAE (architecture, training loop, β-annealing). | 6–7 models, manifold quality metrics (T, C) |
| **4** | Finish VAE debugging. Full evaluation dashboard. Visualizations. Bonus: UMAP+HDBSCAN. Write-up. | Final report, all plots, comparison table |

---

## 8. Key References

- **McCracken, M.W. & Ng, S.** (2016). FRED-MD: A Monthly Database for Macroeconomic Research. *JBES*, 34(4), 574–589.
- **Zheng, K. & Li, Y.** (2021). Regime switching model estimation: spectral clustering hidden Markov model. *Annals of Operations Research*, 303, 297–319.
- **Oliveira, D.C. et al.** (2025). Tactical Asset Allocation with Macroeconomic Regime Detection. *arXiv:2503.11499*.
- **Kutateladze, V.** (2022). The kernel trick for nonlinear factor modeling. *Intl. J. Forecasting*.
- **Ghojogh, B. et al.** (2023). *Elements of Dimensionality Reduction and Manifold Learning*. Springer.
- **Jiang, Z. et al.** (2017). Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering. *IJCAI*.
- **Lee, J.A. & Verleysen, M.** (2009). Quality assessment of dimensionality reduction: Rank-based criteria. *Neurocomputing*.
- **Harding, D. & Pagan, A.** (2006). Synchronization of cycles. *Journal of Econometrics*.
- **Hamilton, J.D.** (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle. *Econometrica*.
- **Fisher, R.A.** (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188.
- **Von Luxburg, U.** (2007). A tutorial on spectral clustering. *Statistics and Computing*.

---

## 9. Dependencies

```
numpy, scipy, pandas, scikit-learn
hmmlearn           # Gaussian HMM
torch              # Mixture VAE
umap-learn         # UMAP (bonus model)
hdbscan            # HDBSCAN (bonus model)
ruptures           # Structural break detection
pyDRMetrics        # Co-ranking, trustworthiness, continuity
matplotlib, seaborn, plotly
fredmd             # Optional: automated FRED-MD pipeline
```
