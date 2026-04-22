#!/usr/bin/env bash
# End-to-end CLI pipeline for Diffusion Map + K-Means (Model 8, multi-step graph view).
#
# Coifman & Lafon (2006) diffusion coordinates: RBF similarity → anisotropy
# correction (α) → Markov conjugate → eigendecomposition → diffusion distance.
# K-Means on the resulting coordinates clusters by multi-step connectivity,
# complementing PCA+KMeans (linear variance) and KernelPCA+KMeans (1-step RKHS).
#
# Populates:
#   results_kmeans       — shared with PCA+KMeans / KernelPCA+KMeans (silhouette, centroids)
#   results_evaluation   — Layer 1/2/3 metrics
#   regime_sequences     — per-month hard labels
#   results/run_<id>/embedding.npz — diffusion coordinates Ψ_t
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/diffusion_map.yaml"

echo "=== Phase 1+2: train DiffusionMap+KMeans ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (silhouette, higher is better) ==="
python -m src.select_exemplar --model DiffusionMap+KMeans

echo
echo "=== Peek at results_kmeans (filtered to DiffusionMap+KMeans) ==="
sqlite3 results/runs.db \
  "SELECT r.run_id, mc.model_name, k.k, k.silhouette_score, k.n_iter
   FROM runs r
   JOIN model_configs mc ON r.model_config_id = mc.model_config_id
   JOIN results_kmeans k ON k.run_id = r.run_id
   WHERE mc.model_name = 'DiffusionMap+KMeans'
   ORDER BY r.run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar DiffusionMap+KMeans
