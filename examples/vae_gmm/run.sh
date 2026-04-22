#!/usr/bin/env bash
# End-to-end CLI pipeline for VAE + GMM (Model 11, deep probabilistic + soft static).
#
# Standard-Gaussian-prior VAE (β-annealed) → posterior mean μ(x) → GMM with
# BIC selection over (covariance_type, k). Complements MixtureVAE by cleanly
# separating the manifold step from the cluster step.
#
# Populates:
#   results_gmm         — shared with PCA+GMM / AE+GMM (BIC, AIC, covariance_type, converged)
#   results_evaluation  — Layer 1/2/3 metrics (includes QPS)
#   regime_sequences    — per-month hard labels + per-component posteriors
#   results/run_<id>/embedding.npz — VAE posterior-mean latent
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/vae_gmm.yaml"

echo "=== Phase 1+2: train VAE+GMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (BIC, lower is better) ==="
python -m src.select_exemplar --model VAE+GMM

echo
echo "=== Peek at results_gmm (filtered to VAE+GMM) ==="
sqlite3 results/runs.db \
  "SELECT r.run_id, mc.model_name, g.k, g.log_likelihood, g.bic, g.aic, g.covariance_type
   FROM runs r
   JOIN model_configs mc ON r.model_config_id = mc.model_config_id
   JOIN results_gmm g ON g.run_id = r.run_id
   WHERE mc.model_name = 'VAE+GMM'
   ORDER BY r.run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar VAE+GMM
