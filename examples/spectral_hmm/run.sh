#!/usr/bin/env bash
# End-to-end CLI pipeline for SC-HMM (Model 6, nonlinear + temporal).
#
# Spectral Clustering Hidden Markov Model (Zheng & Li 2021): rolling features
# → similarity graph → Laplacian eigenvectors → K-Means → transitions.
#
# Populates:
#   results_spectral_hmm — k, silhouette, eigenvalues, eigengaps, startprob,
#                          trans_mat, per-regime means/covars
#   results_evaluation   — Layer 1/2/3 metrics
#   regime_sequences     — per-month hard labels
#   results/run_<id>/embedding.npz — the spectral embedding (Laplacian eigenvectors)
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/spectral_hmm.yaml"

echo "=== Phase 1+2: train SC-HMM ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection ==="
python -m src.select_exemplar --model SC-HMM

echo
echo "=== Peek at results_spectral_hmm ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, n_clusters, silhouette_score
   FROM results_spectral_hmm ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar SC-HMM
