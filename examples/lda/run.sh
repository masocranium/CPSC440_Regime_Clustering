#!/usr/bin/env bash
# End-to-end CLI pipeline for LDA + K-Means (Model 3, supervised linear).
#
# Linear Discriminant Analysis on the NBER (binary) or hand-labeled multiclass
# targets, then K-Means on the discriminant projection.
#
# Populates:
#   results_lda         — mode, n_discriminants, silhouette, CV best_k
#   results_evaluation  — Layer 1/2/3 metrics
#   regime_sequences    — per-month hard labels
#   results/run_<id>/embedding.npz — LDA discriminants
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/lda.yaml"

echo "=== Phase 1+2: train LDA+KMeans ==="
python -m src.run_experiment --config "$CONFIG"

echo
echo "=== Phase 3: evaluate every run missing metrics ==="
python -m src.run_evaluation --all

echo
echo "=== Exemplar selection (silhouette, higher is better) ==="
python -m src.select_exemplar --model LDA+KMeans

echo
echo "=== Peek at results_lda ==="
sqlite3 results/runs.db \
  "SELECT run_id, k, mode, n_discriminants, silhouette_score, best_k
   FROM results_lda ORDER BY run_id DESC LIMIT 5;"

echo
echo "=== Visualize the exemplar ==="
python -m src.run_visualizations --exemplar LDA+KMeans
