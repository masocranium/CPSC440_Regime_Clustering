#!/usr/bin/env bash
# End-to-end CLI pipeline for AE + HMM (Model 10, deep deterministic + temporal).
#
# Plain MLP autoencoder → latent z → Gaussian HMM on z. The HMM adds
# regime persistence via a diagonal-heavy transmat prior (Dirichlet
# pseudo-counts). Selection over (covariance_type, n_states) by BIC.
#
# Populates:
#   results_gaussian_hmm — shared with GaussianHMM / VAE+HMM (BIC, AIC, transmat, startprob, means, covars)
#   results_evaluation   — Layer 1/2/3 metrics (includes QPS — HMM is probabilistic)
#   regime_sequences     — per-month hard labels + per-state posteriors
#   results/run_<id>/embedding.npz — AE latent z
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/ae_hmm.yaml"

echo "=== Phase 1+2: train AE+HMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (BIC, lower is better) ==="
python -m src.select_exemplar --model AE+HMM

echo
echo "=== Peek at results_gaussian_hmm (filtered to AE+HMM) ==="
sqlite3 results/runs.db \
  "SELECT r.run_id, mc.model_name, h.k, h.log_likelihood, h.bic, h.aic, h.converged, h.n_iter
   FROM runs r
   JOIN model_configs mc ON r.model_config_id = mc.model_config_id
   JOIN results_gaussian_hmm h ON h.run_id = r.run_id
   WHERE mc.model_name = 'AE+HMM'
   ORDER BY r.run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar AE+HMM
