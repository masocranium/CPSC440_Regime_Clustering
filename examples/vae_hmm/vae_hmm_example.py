"""Full VAE + HMM pipeline, in Python.

A standard-Gaussian-prior VAE embeds FRED-MD features; the posterior mean
μ(x) is then fed to a Gaussian HMM so transitions encode temporal regime
dynamics on the learned manifold. Selection over (covariance_type, n_states)
by BIC.

Run:
    python examples/vae_hmm/vae_hmm_example.py
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

import numpy as np

from run_experiment import run_experiment
from run_evaluation import evaluate_run
from run_visualizations import (
    plot_embedding, plot_regime_timeline, plot_regime_frequencies,
    plot_time_series_clustering, plot_minmax_heatmap,
)
from select_exemplar import select_exemplars
from db import DBUtils


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'vae_hmm.yaml')


def main():
    # ---- Phase 1 + 2 ----
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    # VAE+HMM writes to results_gaussian_hmm (shared with GaussianHMM / AE+HMM).
    hmm_result = DBUtils.get_gaussian_hmm_result(run_id)
    print("\n[example] results_gaussian_hmm row (VAE variant):")
    print(f"  log_likelihood = {hmm_result['log_likelihood']:.2f}")
    print(f"  BIC            = {hmm_result['bic']:.2f}")
    print(f"  AIC            = {hmm_result['aic']:.2f}")
    print(f"  converged      = {hmm_result['converged']}")
    trans = np.array(hmm_result['trans_mat'])
    print(f"  transmat shape = {trans.shape}")
    print(f"  transmat       = \n{np.round(trans, 3)}")

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar (BIC, lower is better) ----
    picks = select_exemplars(only_model='VAE+HMM')
    info = picks['VAE+HMM']
    print(f"\n[example] VAE+HMM exemplar: run_id={info['run_id']} "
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
