"""Full LDA + K-Means pipeline, in Python.

LDA is the supervised baseline: it uses NBER labels (binary) or hand-labeled
multiclass regimes to find the discriminant directions before clustering.

Run:
    python examples/lda/lda_example.py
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


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'lda.yaml')


def main():
    # ---- Phase 1 + 2 ----
    # lda.yaml defaults to `mode: binary`, which forces k=2 and produces a
    # single discriminant dimension. Flip to `mode: multiclass` in the YAML
    # to run against the 4-class regime labels built in data_loader.py.
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    conn = DBUtils.get_connection()
    df = pd.read_sql_query(
        "SELECT run_id, k, mode, n_discriminants, silhouette_score, best_k, "
        "cv_best_k_train, cv_train_silhouette "
        "FROM results_lda WHERE run_id = ?", conn, params=(run_id,))
    conn.close()
    print("\n[example] results_lda row:")
    print(df.to_string(index=False))

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar ----
    picks = select_exemplars(only_model='LDA+KMeans')
    info = picks['LDA+KMeans']
    print(f"\n[example] LDA+KMeans exemplar: run_id={info['run_id']} "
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
