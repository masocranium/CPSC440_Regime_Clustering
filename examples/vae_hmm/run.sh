#!/usr/bin/env bash
# End-to-end CLI pipeline for VAE + HMM (Model 12, deep probabilistic + temporal).
#
# Standard-Gaussian-prior VAE (β-annealed) → posterior mean μ(x) → Gaussian HMM
# on μ with a diagonal-heavy stickiness prior. Selection over
# (covariance_type, n_states) by BIC.
#
# Populates:
#   results_gaussian_hmm — shared with GaussianHMM / AE+HMM (BIC, AIC, transmat, startprob, means, covars)
#   results_evaluation   — Layer 1/2/3 metrics (includes QPS)
#   regime_sequences     — per-month hard labels + per-state posteriors
#   results/run_<id>/embedding.npz — VAE posterior-mean latent
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/vae_hmm.yaml"

echo "=== Phase 1+2: train VAE+HMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (BIC, lower is better) ==="
python -m src.select_exemplar --model VAE+HMM

echo
echo "=== Peek at results_gaussian_hmm (filtered to VAE+HMM) ==="
sqlite3 results/runs.db \
  "SELECT r.run_id, mc.model_name, h.k, h.log_likelihood, h.bic, h.aic, h.converged, h.n_iter
   FROM runs r
   JOIN model_configs mc ON r.model_config_id = mc.model_config_id
   JOIN results_gaussian_hmm h ON h.run_id = r.run_id
   WHERE mc.model_name = 'VAE+HMM'
   ORDER BY r.run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar VAE+HMM
