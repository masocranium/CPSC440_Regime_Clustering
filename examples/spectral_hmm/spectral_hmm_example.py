"""Full SC-HMM pipeline, in Python.

SC-HMM adapts Zheng & Li (2021) to FRED-MD: rolling window features → PCA →
local-scaled similarity graph → random-walk Laplacian → first-K eigenvectors
→ K-Means → empirical transition matrix.

Run:
    python examples/spectral_hmm/spectral_hmm_example.py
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


CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'spectral_hmm.yaml')


def main():
    # ---- Phase 1 + 2 ----
    run_id = run_experiment(CONFIG_PATH)
    print(f"\n[example] trained run_id={run_id}")

    sc = DBUtils.get_spectral_hmm_result(run_id)
    print("\n[example] results_spectral_hmm row:")
    print(f"  k              = {sc['n_clusters']}")
    print(f"  silhouette     = {sc['silhouette_score']:.4f}")
    eg = np.array(sc['eigengaps'])
    top_gap_idx = int(np.argmax(eg[:15]))
    print(f"  largest eigengap at index {top_gap_idx} "
          f"(value = {eg[top_gap_idx]:.4f})")
    trans = np.array(sc['trans_mat'])
    print(f"  trans_mat      = \n{np.round(trans, 3)}")

    # ---- Phase 3 ----
    metrics = evaluate_run(run_id)
    print(f"\n[example] wrote {len(metrics)} evaluation metrics")

    # ---- Exemplar ----
    picks = select_exemplars(only_model='SC-HMM')
    info = picks['SC-HMM']
    print(f"\n[example] SC-HMM exemplar: run_id={info['run_id']} "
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
