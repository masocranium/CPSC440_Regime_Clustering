#!/usr/bin/env bash
# End-to-end CLI pipeline for QDA + K-Means (Model 4, supervised quadratic).
#
# Quadratic Discriminant Analysis with per-class covariances, clustering on
# the posterior-probability space.
#
# Populates:
#   results_qda         — mode, n_features, silhouette, CV best_k
#   results_evaluation  — Layer 1/2/3 metrics
#   regime_sequences    — per-month hard labels
#   results/run_<id>/embedding.npz — QDA posterior features
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/qda.yaml"

echo "=== Phase 1+2: train QDA+KMeans ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (silhouette, higher is better) ==="
python -m src.select_exemplar --model QDA+KMeans

echo
echo "=== Peek at results_qda ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, mode, n_features, silhouette_score, best_k
   FROM results_qda ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar QDA+KMeans
