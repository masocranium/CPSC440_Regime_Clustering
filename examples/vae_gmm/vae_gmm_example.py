"""Full VAE + GMM pipeline, in Python.

A standard-Gaussian-prior VAE embeds FRED-MD features; the posterior mean
μ(x) is then clustered with GMM, BIC-selected over (covariance_type, k).
Unlike MixtureVAE (joint training with a learned mixture prior), this keeps
the manifold step and the density step cleanly separated.

Run:
    python examples/vae_gmm/vae_gmm_example.py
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


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'vae_gmm.yaml')


def main():
    # ---- Phase 1 + 2 ----
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    # VAE+GMM writes to results_gmm (shared with PCA+GMM and AE+GMM).
    conn = DBUtils.get_connection()
    df = pd.read_sql_query(
        """SELECT r.run_id, mc.model_name, g.k, g.log_likelihood, g.bic, g.aic,
                  g.covariance_type, g.converged
           FROM runs r
           JOIN model_configs mc ON r.model_config_id = mc.model_config_id
           JOIN results_gmm g ON g.run_id = r.run_id
           WHERE r.run_id = ?""", conn, params=(run_id,))
    conn.close()
    print("\n[example] results_gmm row (VAE variant):")
    print(df.to_string(index=False))

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar (BIC, lower is better) ----
    picks = select_exemplars(only_model='VAE+GMM')
    info = picks['VAE+GMM']
    print(f"\n[example] VAE+GMM exemplar: run_id={info['run_id']} "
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
