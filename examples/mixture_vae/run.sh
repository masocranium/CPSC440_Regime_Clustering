#!/usr/bin/env bash
# End-to-end CLI pipeline for the Mixture VAE (Model 7, deep generative).
#
# Variational Deep Embedding (Jiang et al. 2017) with temporal smoothness:
# encoder → latent z → mixture-of-Gaussians prior over z → decoder. Training
# optimizes ELBO = reconstruction + β · KL + λ · ||z_t - z_{t-1}||².
#
# Populates:
#   results_mixture_vae  — final ELBO, reconstruction, KL divergence,
#                          temporal loss, latent_dim, n_clusters, n_epochs
#   results_evaluation   — Layer 1/2/3 metrics (includes QPS — VAE is probabilistic)
#   regime_sequences     — per-month hard labels + per-component posteriors
#   results/run_<id>/embedding.npz — latent z_t trajectory
#
# Training is slow relative to the other models (~200 epochs Adam). Expect a
# few minutes per run on CPU; GPU accelerates but isn't required.
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/mixture_vae.yaml"

echo "=== Phase 1+2: train MixtureVAE ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (by final ELBO, higher is better) ==="
python -m src.select_exemplar --model MixtureVAE

echo
echo "=== Peek at results_mixture_vae ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, final_elbo, reconstruction_loss, kl_divergence,
          temporal_loss, latent_dim, n_clusters, n_epochs
   FROM results_mixture_vae ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar MixtureVAE
