"""Full PCA + GMM pipeline, in Python.

Mirrors examples/gmm/run.sh but uses the package entry points directly.
Each step is annotated with the DB table it touches so you can follow the
data flow without reading the CLI wrappers.

Run:
    python examples/gmm/gmm_example.py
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


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'gmm.yaml')


def main():
    # ---- Phase 1 + 2: transform FRED-MD, fit PCA+GMM, persist ----
    # Writes one row to `results_gmm`, one row per month to `regime_sequences`,
    # and caches the PCA embedding to results/run_<id>/embedding.npz.
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    # ---- Inspect the model-specific results row ----
    conn = DBUtils.get_connection()
    df = pd.read_sql_query(
        "SELECT run_id, k, log_likelihood, bic, aic, covariance_type, converged "
        "FROM results_gmm WHERE run_id = ?", conn, params=(run_id,))
    conn.close()
    print("\n[example] results_gmm row:")
    print(df.to_string(index=False))

    # ---- Phase 3: Layer 1/2/3 metrics ----
    # Writes ~38 rows to `results_evaluation`.
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar selection (winning seed across runs of this model) ----
    # Uses BIC for GMM — lower is better.
    picks = select_exemplars(only_model='PCA+GMM')
    info = picks['PCA+GMM']
    print(f"\n[example] PCA+GMM exemplar: run_id={info['run_id']} "
          f"{info['metric']}={info['value']:.4f} "
          f"(n_candidates={info['n_candidates']})")

    # ---- Visualizations ----
    # Plot the exemplar rather than the new run — if the new run is the
    # exemplar they're the same; otherwise you see the best historical pick.
    exemplar_run_id = info['run_id']
    plot_embedding(exemplar_run_id)
    plot_regime_timeline(exemplar_run_id)
    plot_regime_frequencies(exemplar_run_id)
    plot_time_series_clustering(exemplar_run_id)
    plot_minmax_heatmap(exemplar_run_id)


if __name__ == '__main__':
    main()
