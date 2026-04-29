"""Phase 3 evaluation runner.

Given a `run_id` (or `--all`), loads the cached embedding + regime sequence,
recomputes the preprocessed feature space from the hashed feature set, and
writes every metric from Layers 1-3 to the `results_evaluation` table.

Usage
-----
    python -m src.run_evaluation --run-id 1
    python -m src.run_evaluation --all
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_and_transform, load_nber_recessions, load_oecd_cli_regime
from preprocessor import preprocess_data
from db import DBUtils

from evaluation import manifold_metrics, cluster_metrics, econometric, structural_breaks
from characterization import compute_all as characterize_all


RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))


# ---- Helpers ----

def _load_cached_embedding(run_id, results_dir):
    """Return (Z_df, labels, probs, dates) from results/run_<id>/embedding.npz."""
    path = os.path.join(results_dir, f'run_{run_id}', 'embedding.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No cached embedding at {path}. Re-run run_experiment for run_id={run_id}.")
    data = np.load(path, allow_pickle=True)
    Z = data['Z']
    columns = list(data['columns']) if data['columns'].size else None
    dates = pd.DatetimeIndex([pd.Timestamp(str(d)) for d in data['dates']])
    if columns:
        Z_df = pd.DataFrame(Z, index=dates, columns=columns)
    else:
        Z_df = pd.DataFrame(Z, index=dates)
    labels = data['labels']
    probs = data['probs'] if data['probs'].size else None
    return Z_df, labels, probs, dates


def _reconstruct_feature_space(run_meta):
    """Re-run Phase 1 + preprocessing for the given run's config.

    Returns:
      transformed : raw-transform FRED-MD (used for NBER label alignment).
      X_ref       : scaled + winsorized features *without* PCA — the
                    canonical high-D reference for manifold quality metrics.
    """
    transformed, tcodes_used = load_and_transform()
    prep_cfg = run_meta['hyperparameters'].get('preprocessing', {})
    X_ref = preprocess_data(
        transformed,
        use_pca=False,
        winsor_sigma=prep_cfg.get('winsor_sigma', 5.0),
    )
    return transformed, X_ref


# Entry points 

def evaluate_run(run_id, db_path=None, results_dir=None):
    """Compute all eval layers for one run_id and persist to the DB."""
    if results_dir is None:
        results_dir = RESULTS_DIR

    run_meta = DBUtils.get_run_metadata(run_id, db_path=db_path)
    if run_meta is None:
        raise ValueError(f"run_id={run_id} not found in DB")
    model_name = run_meta['model_name']
    print(f"[run_evaluation] run_id={run_id} model={model_name}")

    Z_df, labels, probs, dates = _load_cached_embedding(run_id, results_dir)
    transformed, X_ref = _reconstruct_feature_space(run_meta)

    # Align references to the embedding's dates (SC-HMM drops leading rows;
    # other models keep all observations).
    X_ref_aligned = X_ref.loc[Z_df.index]

    # NBER labels aligned to the embedding
    nber_full = load_nber_recessions(transformed)
    nber_aligned = nber_full.loc[Z_df.index].values

    oecd_aligned = None
    try:
        oecd_full = load_oecd_cli_regime(transformed.index)
        oecd_aligned = oecd_full.loc[Z_df.index].values
    except Exception as exc:
        print(f"[run_evaluation] OECD CLI load failed: {exc!r}")

    metrics = {}

    # Layer 1: Manifold (compare Z against the pre-PCA scaled feature space)
    try:
        m1 = manifold_metrics.compute_all(X_ref_aligned, Z_df,
                                          nber_labels=nber_aligned)
        for (name, payload) in m1.items():
            metrics[('manifold', name)] = payload
    except Exception as exc:
        print(f"[run_evaluation] Layer 1 failed: {exc!r}")

    # Layer 2: Cluster validity
    try:
        m2 = cluster_metrics.compute_all(Z_df, labels,
                                         nber_labels=nber_aligned,
                                         oecd_labels=oecd_aligned)
        metrics.update(m2)
    except Exception as exc:
        print(f"[run_evaluation] Layer 2 failed: {exc!r}")

    # Layer 3: Econometric concordance
    try:
        m3 = econometric.compute_all(labels, nber_aligned, probs=probs,
                                     oecd_labels=oecd_aligned)
        metrics.update(m3)
    except Exception as exc:
        print(f"[run_evaluation] Layer 3 failed: {exc!r}")

    # Layer 3.5: Structural break concordance (model-free ground truth)
    try:
        m35 = structural_breaks.compute_all(
            X_ref_aligned, labels,
            transformed=transformed, dates=Z_df.index)
        metrics.update(m35)
    except Exception as exc:
        print(f"[run_evaluation] Layer 3.5 failed: {exc!r}")

    # Layer 4: Post-hoc regime characterisation in original FRED-MD feature space (§6.5)
    try:
        m4 = characterize_all(X_ref_aligned, labels, nber_aligned, top_n=20)
        metrics.update(m4)
    except Exception as exc:
        print(f"[run_evaluation] Layer 4 (characterization) failed: {exc!r}")

    DBUtils.save_evaluation_metrics(run_id, metrics, db_path=db_path)
    print(f"[run_evaluation] run_id={run_id} wrote {len(metrics)} metrics")
    return metrics


def evaluate_all(db_path=None, results_dir=None):
    runs = DBUtils.list_runs(db_path=db_path)
    if runs.empty:
        print("[run_evaluation] No runs in DB.")
        return
    for _, row in runs.iterrows():
        try:
            evaluate_run(int(row['run_id']), db_path=db_path, results_dir=results_dir)
        except Exception as exc:
            print(f"[run_evaluation] run_id={row['run_id']} failed: {exc!r}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate one or all persisted runs.")
    parser.add_argument('--run-id', type=int, default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--db', default=None)
    parser.add_argument('--results-dir', default=None)
    args = parser.parse_args()

    if args.all:
        evaluate_all(db_path=args.db, results_dir=args.results_dir)
    elif args.run_id is not None:
        evaluate_run(args.run_id, db_path=args.db, results_dir=args.results_dir)
    else:
        parser.error("Specify either --run-id N or --all")


if __name__ == '__main__':
    main()
