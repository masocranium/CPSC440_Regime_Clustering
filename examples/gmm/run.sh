#!/usr/bin/env bash
# End-to-end CLI pipeline for PCA + GMM (Model 2, probabilistic linear).
#
# Replaces K-Means with a Gaussian Mixture in the PCA space: soft regime
# assignments, model-selection via BIC, per-regime covariance matrices.
#
# Populates:
#   results_gmm         — log-likelihood, BIC, AIC, covariance_type, converged
#   results_evaluation  — Layer 1/2/3 metrics (includes QPS — GMM is probabilistic)
#   regime_sequences    — per-month hard labels + responsibilities
#   results/run_<id>/embedding.npz — PCA scores
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/gmm.yaml"

echo "=== Phase 1+2: train PCA+GMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (BIC, lower is better) ==="
python -m src.select_exemplar --model PCA+GMM

echo
echo "=== Peek at results_gmm ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, log_likelihood, bic, aic, covariance_type, converged
   FROM results_gmm ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar PCA+GMM
