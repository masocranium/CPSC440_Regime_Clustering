"""Exemplar selection.

For each model_name in runs.db, pick the single run_id that best represents
that model — i.e. the "winning seed" from a multi-run sweep. The metric and
optimization direction per model are fixed by the table below.

Usage
-----
    python -m src.select_exemplar
    python -m src.select_exemplar --db results/runs.db --out results/exemplars.json
    python -m src.select_exemplar --model MixtureVAE   # narrow to one model

Downstream:
    import json
    exemplars = json.load(open('results/exemplars.json'))
    mv_run_id = exemplars['MixtureVAE']['run_id']     # use for visualization
"""
import os
import sys
import json
import sqlite3
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
DEFAULT_DB = os.path.join(RESULTS_DIR, 'runs.db')
DEFAULT_OUT = os.path.join(RESULTS_DIR, 'exemplars.json')


# model_name -> (results_table, metric_column, direction)
#
# direction = 'max' for higher-is-better, 'min' for lower-is-better.
# KMeans-family models rank by silhouette; density models by their natural
# likelihood (BIC for GMM/HMM, final ELBO for the VAE).
SELECTION_RULES = {
    'PCA+KMeans':          ('results_kmeans',        'silhouette_score', 'max'),
    'KernelPCA+KMeans':    ('results_kmeans',        'silhouette_score', 'max'),
    'DiffusionMap+KMeans': ('results_kmeans',        'silhouette_score', 'max'),
    'LDA+KMeans':          ('results_lda',           'silhouette_score', 'max'),
    'QDA+KMeans':          ('results_qda',           'silhouette_score', 'max'),
    'SC-HMM':              ('results_spectral_hmm',  'silhouette_score', 'max'),
    'PCA+GMM':             ('results_gmm',           'bic',              'min'),
    'AE+GMM':              ('results_gmm',           'bic',              'min'),
    'VAE+GMM':             ('results_gmm',           'bic',              'min'),
    'GaussianHMM':         ('results_gaussian_hmm',  'bic',              'min'),
    'AE+HMM':              ('results_gaussian_hmm',  'bic',              'min'),
    'VAE+HMM':             ('results_gaussian_hmm',  'bic',              'min'),
    'FA+HMM':              ('results_gaussian_hmm',  'bic',              'min'),
    'MixtureVAE':          ('results_mixture_vae',   'final_elbo',       'max'),
}


def _fetch_candidates(conn, model_name, table, metric_col, k=None):
    """Return list of (run_id, metric_value, model_config_id) for a model.

    If `k` is provided, only rows where the results table's `k` column equals
    that value are returned. All results_* tables expose `k` uniformly.
    """
    params = [model_name]
    k_clause = ""
    if k is not None:
        k_clause = f" AND t.k = ?"
        params.append(int(k))
    sql = f"""
        SELECT r.run_id, t.{metric_col}, r.model_config_id
        FROM runs r
        JOIN model_configs mc ON r.model_config_id = mc.model_config_id
        JOIN {table} t ON r.run_id = t.run_id
        WHERE mc.model_name = ?
          AND t.{metric_col} IS NOT NULL{k_clause}
        ORDER BY r.run_id
    """
    return conn.execute(sql, params).fetchall()


def _resolve_k_for_model(k, model_name):
    """Accept scalar int, per-model dict, or None. Return int or None."""
    if k is None:
        return None
    if isinstance(k, dict):
        return k.get(model_name)
    return int(k)


def select_exemplars(db_path=DEFAULT_DB, only_model=None, k=None):
    """Return dict: model_name -> {run_id, metric, value, direction, n_candidates}.

    Parameters
    ----------
    k : int, dict, or None
        If int, restrict every model's candidate pool to runs at that K.
        If dict (e.g. {'PCA+GMM': 3, 'GaussianHMM': 5}), apply per model.
        If None (default), consider all runs — the historical behavior.

    Models with zero runs matching the filter are silently skipped.
    """
    conn = sqlite3.connect(db_path)
    out = {}
    for model_name, (table, metric_col, direction) in SELECTION_RULES.items():
        if only_model and model_name != only_model:
            continue
        k_for_model = _resolve_k_for_model(k, model_name)
        rows = _fetch_candidates(conn, model_name, table, metric_col, k=k_for_model)
        if not rows:
            continue  # model never ran at this K, or no seed produced a metric

        pick = max(rows, key=lambda r: r[1]) if direction == 'max' else min(rows, key=lambda r: r[1])
        out[model_name] = {
            'run_id': pick[0],
            'metric': metric_col,
            'value': float(pick[1]),
            'direction': direction,
            'k': k_for_model,
            'n_candidates': len(rows),
            'all_candidates': [{'run_id': r[0], 'value': float(r[1])} for r in rows],
        }
    conn.close()
    return out


def _print_summary(exemplars):
    print(f"{'model':20s} {'run_id':>8s} {'metric':>20s} {'value':>14s}  candidates")
    print('-' * 80)
    for name, info in exemplars.items():
        others = ', '.join(
            f"r{c['run_id']}={c['value']:.4g}" + ('*' if c['run_id'] == info['run_id'] else '')
            for c in info['all_candidates']
        )
        print(f"{name:20s} {info['run_id']:>8d} {info['metric']:>20s} "
              f"{info['value']:>14.6g}  [{others}]")


def main():
    parser = argparse.ArgumentParser(description="Pick the exemplar run per model.")
    parser.add_argument('--db', default=DEFAULT_DB,
                        help=f"Path to runs.db (default {DEFAULT_DB}).")
    parser.add_argument('--out', default=DEFAULT_OUT,
                        help=f"Output JSON path (default {DEFAULT_OUT}).")
    parser.add_argument('--model', default=None,
                        help="If set, only resolve this one model_name.")
    parser.add_argument('--k', type=int, default=None,
                        help="If set, restrict candidates to runs at this K.")
    parser.add_argument('--no-write', action='store_true',
                        help="Print summary but do not write the JSON file.")
    args = parser.parse_args()

    exemplars = select_exemplars(db_path=args.db, only_model=args.model, k=args.k)
    if not exemplars:
        print("No exemplars found. Is the DB path correct and are any runs finished?")
        return

    _print_summary(exemplars)

    if not args.no_write:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(exemplars, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == '__main__':
    main()
