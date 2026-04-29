#!/usr/bin/env bash
# End-to-end CLI pipeline for PCA + K-Means (Model 1, linear baseline).
#
# The simplest model in the zoo: FRED-MD → standardize → PCA → K-Means. Serves
# as the linear reference point every other model is compared against.
#
# Populates:
#   results_kmeans      — inertia, silhouette, iter count
#   results_evaluation  — Layer 1/2/3 metrics
#   regime_sequences    — per-month hard labels
#   results/run_<id>/embedding.npz — PCA scores
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/baseline.yaml"

echo "=== Phase 1+2: train PCA+KMeans ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (silhouette, higher is better) ==="
python -m src.select_exemplar --model PCA+KMeans

echo
echo "=== Peek at results_kmeans ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, inertia, silhouette_score, n_iter
   FROM results_kmeans ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar PCA+KMeans
