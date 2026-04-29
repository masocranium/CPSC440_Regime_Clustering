#!/usr/bin/env bash
# End-to-end CLI pipeline for the Gaussian HMM (Model 5, temporal dynamics).
#
# Baum-Welch over Gaussian emissions. Adds explicit regime persistence via the
# transition matrix estimated from the data (diagonal-heavy prior in YAML).
#
# Populates:
#   results_gaussian_hmm — log-likelihood, BIC, AIC, transmat, converged
#   results_evaluation   — Layer 1/2/3 metrics (includes QPS — HMM is probabilistic)
#   regime_sequences     — per-month hard labels + forward-backward posteriors
#   results/run_<id>/embedding.npz — preprocessed (pre-PCA) feature trajectory
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/hmm.yaml"

echo "=== Phase 1+2: train GaussianHMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (BIC, lower is better) ==="
python -m src.select_exemplar --model GaussianHMM

echo
echo "=== Peek at results_gaussian_hmm ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, log_likelihood, bic, aic, converged, n_iter
   FROM results_gaussian_hmm ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar GaussianHMM
