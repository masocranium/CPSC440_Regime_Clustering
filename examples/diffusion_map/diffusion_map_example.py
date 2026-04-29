"""Full DiffusionMap + K-Means pipeline, in Python.

Multi-step graph embedding (Coifman & Lafon 2006): RBF similarity → anisotropy
correction (α) → symmetric-normalized Markov conjugate → eigendecomposition.
The resulting diffusion coordinates are Euclidean in "diffusion distance"
space, so K-Means on them clusters by multi-step connectivity rather than
by 1-step Euclidean proximity.

Run:
    python examples/diffusion_map/diffusion_map_example.py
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


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'diffusion_map.yaml')


def main():
    # ---- Phase 1 + 2 ----
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    # DiffusionMap shares results_kmeans with the linear and kernel variants.
    conn = DBUtils.get_connection()
    df = pd.read_sql_query(
        """SELECT r.run_id, mc.model_name, k.k, k.silhouette_score, k.n_iter
           FROM runs r
           JOIN model_configs mc ON r.model_config_id = mc.model_config_id
           JOIN results_kmeans k ON k.run_id = r.run_id
           WHERE r.run_id = ?""", conn, params=(run_id,))
    conn.close()
    print("\n[example] results_kmeans row (diffusion variant):")
    print(df.to_string(index=False))

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar (silhouette, higher is better) ----
    picks = select_exemplars(only_model='DiffusionMap+KMeans')
    info = picks['DiffusionMap+KMeans']
    print(f"\n[example] DiffusionMap+KMeans exemplar: run_id={info['run_id']} "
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
