# Pipeline Guide

End-to-end reference for running, evaluating, and visualizing every model in
this repository. Covers the CLI, the underlying Python entry points, the
database tables each model populates, and the exemplar/aggregation tooling.

See `README.md` for the research framing (model hierarchy, evaluation layers,
ground-truth sources). This file is strictly about _how to run things_.

---

## 1. Environment Setup

```bash
# From the project root
python -m venv .venv
source .venv/Scripts/activate         # Git Bash on Windows
# or: .venv\Scripts\activate.bat      # cmd.exe
# or: source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

The FRED-MD snapshot lives at `data/fred_md/current.csv` and is the only
input required — the data loader reads it directly (no network calls during
training). `data/oecd_cli.csv` is cached for the OECD ground-truth layer in
evaluation.

---

## 2. Configs

Every model is driven by a YAML file in `configs/`. The model is selected by
the top-level `model_name` field.

| Config file          | `model_name`                               |
| -------------------- | ------------------------------------------ |
| `baseline.yaml`      | `PCA+KMeans`                               |
| `gmm.yaml`           | `PCA+GMM`                                  |
| `lda.yaml`           | `LDA+KMeans`                               |
| `qda.yaml`           | `QDA+KMeans`                               |
| `hmm.yaml`           | `GaussianHMM`                              |
| `kernel_pca.yaml`    | `KernelPCA+KMeans`                         |
| `spectral_hmm.yaml`  | `SC-HMM`                                   |
| `mixture_vae.yaml`   | `MixtureVAE`                               |
| `diffusion_map.yaml` | `DiffusionMap+KMeans`                      |
| `ae_gmm.yaml`        | `AE+GMM`                                   |
| `ae_hmm.yaml`        | `AE+HMM`                                   |
| `vae_gmm.yaml`       | `VAE+GMM`                                  |
| `vae_hmm.yaml`       | `VAE+HMM`                                  |
| `umap_hdbscan.yaml`  | `UMAP+HDBSCAN` _(bonus, `enabled: false`)_ |

Every run writes its artifacts under `results/run_<id>/` (the folder layout
is keyed by `run_id`, not by model). DB bookkeeping — feature set hash,
model config hash, regime labels, and Layer 1/2/3 evaluation metrics — lives
in `results/runs.db`.

---

## 3. Training Runs

### 3.1 Single run (one seed, one K sweep from the config)

```bash
python -m src.run_experiment --config configs/gmm.yaml
```

Output:

```
[data_loader] dropped 3 cols (>5% missing): [...]
[run_experiment] model=PCA+GMM feature_set_id=1 model_config_id=17 run_id=75
[run_experiment] run_id=75 complete (771 observations, k=3)
```

What happened:

- `feature_set_id=1` — the hashed FRED-MD feature set (same across every run
  that uses this snapshot + preprocessing combination).
- `model_config_id=17` — the hashed GMM hyperparameter block
  (covariance_type=diag, k_range=[2..6], n_init=20, …).
- `run_id=75` — one row in `runs`, one row in `results_gmm`, 771 rows in
  `regime_sequences`, and `results/run_75/embedding.npz` on disk.

The BIC-selected k (k=3 in the example) is the one persisted. The inner k
sweep itself is _not_ persisted as separate rows — use `--k-sweep` (§3.3)
if you want one run per K.

### 3.2 Multi-seed sweep

Train the same config with N different random seeds:

```bash
python -m src.run_experiment --config configs/gmm.yaml --n-runs 5 --base-seed 42
```

Seeds 42, 43, 44, 45, 46 become five distinct rows in `model_configs`
(different `hyperparameters_hash`) and five distinct `run_id`s. Every
`random_state` in the config tree is overridden — `kmeans.random_state`,
`training.random_state`, etc.

If `--base-seed` is omitted, the first run uses the config's own
`random_state` and subsequent runs increment from there.

### 3.3 K-sweep (pin K to a specific value per run)

```bash
python -m src.run_experiment --config configs/gmm.yaml --n-runs 3 --base-seed 42
# then, from run_all:
python -m src.run_all --only gmm.yaml --k-sweep 2,3,4,5,6 --n-runs 3 --base-seed 42
```

Each `(K, seed)` pair becomes a separate `run_id`. The downstream exemplar
selector can then pin to a specific K — e.g., "show me the best GMM at K=4"
— via `--k 4`.

### 3.4 Running every enabled config

```bash
# All enabled configs, one run each.
python -m src.run_all

# Train only; evaluate later via `src.run_evaluation --all`.
python -m src.run_all --skip-eval

# Limit to specific configs.
python -m src.run_all --only baseline.yaml,gmm.yaml,hmm.yaml

# 5 runs per config, one per seed (42–46). For error bars / stability.
python -m src.run_all --n-runs 5 --base-seed 42

# Per-config seed budget; overrides `--n-runs` for listed configs.
python -m src.run_all --n-runs-per-model "mixture_vae.yaml=10,spectral_hmm.yaml=5"

# Pin K per run. One run per (config, K, seed): 9 × 5 × 3 = 135 runs.
python -m src.run_all --k-sweep 2,3,4,5,6 --n-runs 3 --base-seed 42
```

### 3.5 Worked example: `PCA+GMM`

```bash
python -m src.run_experiment --config configs/gmm.yaml
```

1. `load_and_transform()` reads `data/fred_md/current.csv`, applies the
   McCracken & Ng tcodes, and drops rows with any remaining NaN. ~122 columns
   and ~771 monthly observations survive.
2. `preprocess_data()` z-scores, winsorizes at ±5σ, and applies PCA to 80%
   variance (per `gmm.yaml` → `preprocessing.pca_variance: 0.80`). The output
   is a `DataFrame` of shape `(771, ~16)`.
3. `pca_gmm.fit_pca_gmm()` fits a `GaussianMixture` for every k in
   `[2, 3, 4, 5, 6]` and selects the best by BIC.
4. `DBUtils.save_gmm_result()` writes one row to `results_gmm`:

   | run_id | k   | log_likelihood | bic     | aic     | covariance_type | n_components | converged |
   | ------ | --- | -------------- | ------- | ------- | --------------- | ------------ | --------- |
   | 75     | 3   | -15234.1       | 30987.3 | 30812.4 | diag            | 3            | 1         |

5. `DBUtils.save_regime_sequences()` writes 771 rows (one per month) to
   `regime_sequences` with both the hard label and the 3-way probability
   vector.
6. `embedding.npz` is written to `results/run_75/` containing the PCA-reduced
   `Z`, dates, labels, and probabilities.

---

## 4. Evaluation

```bash
# Evaluate one specific run
python -m src.run_evaluation --run-id 75

# Evaluate every run that doesn't have metrics yet (re-runs are idempotent)
python -m src.run_evaluation --all
```

Output:

```
[run_evaluation] run_id=75 model=PCA+GMM
[run_evaluation] run_id=75 wrote 38 metrics
```

The 38 rows land in `results_evaluation`, one per `(metric_layer,
metric_name)` pair:

- **`manifold`** — `trustworthiness`, `continuity`, `q_nx`, `r_nx`, `lcmc`,
  plus temporal smoothness / autocorrelation diagnostics.
- **`cluster`** — `silhouette`, `davies_bouldin`, `calinski_harabasz`,
  `ari_nber`, `ami_nber`, `v_measure_nber`, `fowlkes_mallows_nber`, and the
  `_oecd` counterparts.
- **`econ`** — `qps_nber`, `harding_pagan_ci_nber`,
  `turning_point_f1_w3_nber`, duration ratios, and the OECD versions.
- **`structural_break`** — Hausdorff / Rand distance between detected breaks
  and model regime switches.

Metrics that don't apply to a given model (e.g., `qps_nber` for a hard-label
model) are simply skipped — their row is absent, and the aggregator renders
"N/A".

---

## 5. Exemplar Selection

A multi-seed / multi-K sweep populates dozens of runs per model. The
exemplar is the single "winning" run per model, by the per-family rule:

| Model family          | Winning metric     | Direction |
| --------------------- | ------------------ | --------- |
| `PCA+KMeans`          | `silhouette_score` | max       |
| `KernelPCA+KMeans`    | `silhouette_score` | max       |
| `DiffusionMap+KMeans` | `silhouette_score` | max       |
| `LDA+KMeans`          | `silhouette_score` | max       |
| `QDA+KMeans`          | `silhouette_score` | max       |
| `SC-HMM`              | `silhouette_score` | max       |
| `PCA+GMM`             | `bic`              | min       |
| `AE+GMM`              | `bic`              | min       |
| `VAE+GMM`             | `bic`              | min       |
| `GaussianHMM`         | `bic`              | min       |
| `AE+HMM`              | `bic`              | min       |
| `VAE+HMM`             | `bic`              | min       |
| `MixtureVAE`          | `final_elbo`       | max       |

```bash
# Write results/exemplars.json for all models
python -m src.select_exemplar

# Narrow to one model (prints, can skip file write)
python -m src.select_exemplar --model MixtureVAE --no-write

# Pin the pool to K=4
python -m src.select_exemplar --k 4
```

Sample output:

```
model                run_id               metric          value  candidates
--------------------------------------------------------------------------------
PCA+KMeans                1       silhouette_score      0.08829  [r1=0.08829*, r2=0.06237, r3=0.05414, r4=0.04925, r65=0.05182]
KernelPCA+KMeans         13       silhouette_score      0.24876  [r10=0.17935, r11=0.20123, r12=0.21345, r13=0.24876*, r14=0.22111]
PCA+GMM                  17                    bic  30812.40000  [r15=30923.1, r16=30894.7, r17=30812.4*, r18=30877.2, r19=30901.5]
...
wrote results/exemplars.json
```

---

## 6. Visualizations

```bash
# Every per-run plot (embedding, timeline, frequency, state-probs, heatmap)
python -m src.run_visualizations --run-id 75

# Exemplar for one model
python -m src.run_visualizations --exemplar PCA+GMM

# Exemplar for every model, sequentially
python -m src.run_visualizations --all-exemplars

# The 2×2 cross-model comparison (ARI, trustworthiness, silhouette, QPS)
python -m src.run_visualizations --compare

# Pin the comparison to runs at K=4
python -m src.run_visualizations --compare --k 4

# Different K per model in the comparison
python -m src.run_visualizations --compare --k-per-model "PCA+GMM=3,GaussianHMM=5"
```

Each `--run-id` / `--exemplar` / `--all-exemplars` invocation produces five
figures in order:

1. **Embedding scatter** — `Z[:, 0]` vs. `Z[:, 1]` colored by regime.
2. **Regime timeline** — step plot over time, NBER recessions shaded grey.
3. **Regime frequency** — percentage of months spent in each regime.
4. **State probabilities** — stackplot of per-month regime posteriors.
   Falls back to one-hot for hard-label models (KMeans, LDA, etc.).
5. **Min-max regime heatmap** — RPI / UNRATE / FEDFUNDS / CPIAUCSL / S&P 500
   averages per regime, min-max normalized.

`--compare` produces one 2×2 figure with bar charts across models.

---

## 7. Summary Table (README §4.6)

```bash
# Latest run per model → markdown on stdout
python -m src.aggregate_eval

# CSV to disk
python -m src.aggregate_eval --format csv --output results/summary.csv

# One row per run instead of latest-per-model
python -m src.aggregate_eval --all-runs

# Include duration ratios, AMI, OECD concordance, etc.
python -m src.aggregate_eval --extras
```

Sample markdown output:

```
| Model            | run_id | k | T(k)  | C(k)  | Silhouette | DBI   | ARI vs NBER | QPS   | Concordance | TP F1 |
|------------------|--------|---|-------|-------|------------|-------|-------------|-------|-------------|-------|
| PCA+KMeans       | 1      | 3 | 0.842 | 0.791 | 0.088      | 2.314 | 0.041       | N/A   | 0.684       | 0.200 |
| PCA+GMM          | 75     | 3 | 0.842 | 0.791 | 0.071      | 2.456 | 0.112       | 0.248 | 0.731       | 0.333 |
| LDA+KMeans       | 5      | 2 | 0.822 | 0.778 | 0.241      | 1.542 | 0.389*      | N/A   | 0.891*      | 0.500 |
| GaussianHMM      | 30     | 3 | 0.842 | 0.791 | 0.081      | 2.203 | 0.198       | 0.219 | 0.792       | 0.462 |
| KernelPCA+KMeans | 13     | 4 | 0.781 | 0.742 | 0.249      | 1.832 | 0.124       | N/A   | 0.703       | 0.286 |
| SC-HMM           | 40     | 3 | 0.798 | 0.770 | 0.164      | 1.912 | 0.173       | N/A   | 0.751       | 0.400 |
| MixtureVAE       | 64     | 3 | 0.712 | 0.698 | 0.102      | 2.611 | 0.142       | 0.302 | 0.720       | 0.385 |
```

LDA's `*`-flagged metrics are the supervised ceiling (§4.6 footnote).

---

## 8. Regime Characterization (README §6.5)

This step aggregates post-hoc characterization metrics (e.g., original-space silhouette, macro-variable alignment, dominant variable groups, and top-20 discriminating features per model). By default, it reads Layer 4 metrics from `results_evaluation` in the DB. Note you must run training (python -m src.run_all) and build the examplars cache file for the following to execute properly (python -m src.select_exemplar).

```bash
# Markdown table of exemplar runs on stdout (Table 6)
python -m src.run_characterization

# Top 20 similar features dynamically for each model in Appendix C markdown
python -m src.run_characterization --appendix-c

# Feature proportion / representation output
python -m src.run_characterization --group-concentration

# CSV to disk
python -m src.run_characterization --format csv --output results/characterization.csv

# Recompute characterization entirely from raw data (skipping DB cache)
python -m src.run_characterization --recompute

# Recompute for a single run
python -m src.run_characterization --run-id 75 --recompute

# Run for every run in the DB (not just exemplars)
python -m src.run_characterization --all-runs
```

Sample output:

```
| Model            | Orig-Sil | Align | Dominant group   |
|------------------|----------|-------|------------------|
| PCA+GMM          | 0.052    | 0.81  | Output/Income    |
...
```

---

## 9. Direct DB Queries

All artifacts are in `results/runs.db`. Convenient queries:

```bash
sqlite3 results/runs.db "SELECT run_id, model_name, run_date \
  FROM runs r JOIN model_configs m ON r.model_config_id = m.model_config_id \
  ORDER BY run_id DESC LIMIT 10;"

sqlite3 results/runs.db "SELECT run_id, k, bic, aic \
  FROM results_gmm ORDER BY bic ASC LIMIT 5;"

sqlite3 results/runs.db "SELECT metric_name, metric_value \
  FROM results_evaluation \
  WHERE run_id = 75 AND metric_layer = 'cluster';"
```

---

## 10. Python Examples

For each model, a runnable Python script lives at
`examples/<model>/<model>_example.py` showing the full pipeline (load →
preprocess → train → persist → evaluate → plot) without the CLI wrapper.
A `run.sh` alongside it shows the pure-terminal equivalent.

| Model                 | Example folder            |
| --------------------- | ------------------------- |
| `PCA+KMeans`          | `examples/baseline/`      |
| `PCA+GMM`             | `examples/gmm/`           |
| `LDA+KMeans`          | `examples/lda/`           |
| `QDA+KMeans`          | `examples/qda/`           |
| `GaussianHMM`         | `examples/hmm/`           |
| `KernelPCA+KMeans`    | `examples/kernel_pca/`    |
| `SC-HMM`              | `examples/spectral_hmm/`  |
| `MixtureVAE`          | `examples/mixture_vae/`   |
| `DiffusionMap+KMeans` | `examples/diffusion_map/` |
| `AE+GMM`              | `examples/ae_gmm/`        |
| `AE+HMM`              | `examples/ae_hmm/`        |
| `VAE+GMM`             | `examples/vae_gmm/`       |
| `VAE+HMM`             | `examples/vae_hmm/`       |
