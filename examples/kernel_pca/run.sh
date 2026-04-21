#!/usr/bin/env bash
# End-to-end CLI pipeline for Kernel PCA + K-Means (Model 5.5, nonlinear).
#
# Swaps linear PCA for Kernel PCA (RBF by default) to capture nonlinear
# structure in the FRED-MD feature space before clustering.
#
# Populates:
#   results_kmeans      — inertia, silhouette, iter count (shared with baseline;
#                         filter by model_name='KernelPCA+KMeans')
#   results_evaluation  — Layer 1/2/3 metrics
#   regime_sequences    — per-month hard labels
#   results/run_<id>/embedding.npz — kernel PCA embedding
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/kernel_pca.yaml"

echo "=== Phase 1+2: train KernelPCA+KMeans ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (silhouette, higher is better) ==="
python -m src.select_exemplar --model KernelPCA+KMeans

echo
echo "=== Peek at results_kmeans (kernel variant) ==="
sqlite3 results/runs.db \
  "SELECT r.run_id, mc.model_name, k.k, k.silhouette_score, k.n_iter
   FROM runs r
   JOIN model_configs mc ON r.model_config_id = mc.model_config_id
   JOIN results_kmeans k ON k.run_id = r.run_id
   WHERE mc.model_name = 'KernelPCA+KMeans'
   ORDER BY r.run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar KernelPCA+KMeans
