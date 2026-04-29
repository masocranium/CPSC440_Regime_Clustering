"""Full QDA + K-Means pipeline, in Python.

QDA extends LDA with per-class covariances. The clustering operates on the
posterior probability space instead of a linear discriminant projection.

Run:
    python examples/qda/qda_example.py
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

import pandas as pd

from run_experiment import run_experiment
from run_evaluation import evaluate_run
from run_visualizations import (
    plot_embedding, plot_regime_timeline, plot_regime_frequencies,
    plot_time_series_clustering, plot_minmax_heatmap,
)
from select_exemplar import select_exemplars
from db import DBUtils


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'qda.yaml')


def main():
    # ---- Phase 1 + 2 ----
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    conn = DBUtils.get_connection()
    df = pd.read_sql_query(
        "SELECT run_id, k, mode, n_features, silhouette_score, best_k, "
        "cv_best_k_train, cv_train_silhouette "
        "FROM results_qda WHERE run_id = ?", conn, params=(run_id,))
    conn.close()
    print("\n[example] results_qda row:")
    print(df.to_string(index=False))

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar ----
    picks = select_exemplars(only_model='QDA+KMeans')
    info = picks['QDA+KMeans']
    print(f"\n[example] QDA+KMeans exemplar: run_id={info['run_id']} "
          f"{info['metric']}={info['value']:.4f} "
          f"(n_candidates={info['n_candidates']})")

    # ---- Visualizations ----
    exemplar_run_id = info['run_id']
    plot_embedding(exemplar_run_id)
    plot_regime_timeline(exemplar_run_id)
    plot_regime_frequencies(exemplar_run_id)
    plot_time_series_clustering(exemplar_run_id)
    plot_minmax_heatmap(exemplar_run_id)


if __name__ == '__main__':
    main()
