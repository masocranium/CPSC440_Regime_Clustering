#!/usr/bin/env bash
# End-to-end CLI pipeline for AE + GMM (Model 9, deep deterministic + soft static).
#
# Plain MLP autoencoder → latent z → GMM on z with BIC selection over
# (covariance_type, k). The deterministic counterpart to VAE+GMM and the
# static counterpart to AE+HMM.
#
# Populates:
#   results_gmm         — shared with PCA+GMM / VAE+GMM (BIC, AIC, covariance_type, converged)
#   results_evaluation  — Layer 1/2/3 metrics (includes QPS — GMM is probabilistic)
#   regime_sequences    — per-month hard labels + per-component posteriors
#   results/run_<id>/embedding.npz — AE latent z
#
# Training is noticeably slower than linear baselines; expect ~minutes per run on CPU.
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/ae_gmm.yaml"

echo "=== Phase 1+2: train AE+GMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (BIC, lower is better) ==="
python -m src.select_exemplar --model AE+GMM

echo
echo "=== Peek at results_gmm (filtered to AE+GMM) ==="
sqlite3 results/runs.db \
  "SELECT r.run_id, mc.model_name, g.k, g.log_likelihood, g.bic, g.aic, g.covariance_type
   FROM runs r
   JOIN model_configs mc ON r.model_config_id = mc.model_config_id
   JOIN results_gmm g ON g.run_id = r.run_id
   WHERE mc.model_name = 'AE+GMM'
   ORDER BY r.run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar AE+GMM
