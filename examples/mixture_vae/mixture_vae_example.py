"""Full Mixture VAE pipeline, in Python.

VaDE-style model with a mixture-of-Gaussians prior and a temporal smoothness
regularizer. Produces both hard regime labels and per-component posteriors.

Training takes noticeably longer than the other models (defaults to 200 Adam
epochs). Reduce `training.n_epochs` in configs/mixture_vae.yaml for a smoke
test, or run with a shorter config copy:

    cp configs/mixture_vae.yaml configs/mixture_vae_fast.yaml
    # edit training.n_epochs: 20 in the copy
    python examples/mixture_vae/mixture_vae_example.py

Run:
    python examples/mixture_vae/mixture_vae_example.py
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


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'mixture_vae.yaml')


def main():
    # ---- Phase 1 + 2 ----
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    conn = DBUtils.get_connection()
    df = pd.read_sql_query(
        "SELECT run_id, k, final_elbo, reconstruction_loss, kl_divergence, "
        "temporal_loss, latent_dim, n_clusters, n_epochs "
        "FROM results_mixture_vae WHERE run_id = ?",
        conn, params=(run_id,))
    conn.close()
    print("\n[example] results_mixture_vae row:")
    print(df.to_string(index=False))

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar (final ELBO, higher is better) ----
    picks = select_exemplars(only_model='MixtureVAE')
    info = picks['MixtureVAE']
    print(f"\n[example] MixtureVAE exemplar: run_id={info['run_id']} "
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
