"""Aggregate per-run evaluation metrics into the README §4.6 summary table.

Pulls metrics from `results_evaluation`, joins model names from `model_configs`,
and pivots into one row per model with the columns specified in README §4.6:

    | Model | T(k) | C(k) | Silhouette | DBI | ARI vs NBER | QPS | Concordance | TP F1 |

If multiple runs exist for the same model, the most recent `run_id` wins (override
with --all-runs to emit one row per run).

Usage
-----
    python -m src.aggregate_eval                    # markdown to stdout
    python -m src.aggregate_eval --format csv --output results/summary.csv
    python -m src.aggregate_eval --all-runs         # one row per run
"""
import os
import sys
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from db import DBUtils


_RESULTS_TABLES = (
    'results_kmeans', 'results_gmm', 'results_lda', 'results_qda',
    'results_gaussian_hmm', 'results_mixture_vae', 'results_spectral_hmm',
)


def _fetch_k_map(db_path=None):
    """Return {run_id: k} by unioning the `k` column across every results_* table."""
    conn = DBUtils.get_connection(db_path)
    frames = []
    for t in _RESULTS_TABLES:
        try:
            frames.append(pd.read_sql_query(f"SELECT run_id, k FROM {t}", conn))
        except Exception:
            pass
    conn.close()
    if not frames:
        return {}
    merged = pd.concat(frames, ignore_index=True).dropna(subset=['k'])
    merged = merged.drop_duplicates('run_id')
    return dict(zip(merged['run_id'].astype(int), merged['k'].astype(int)))


# README §4.6 column → (metric_layer, metric_name) in results_evaluation.
# QPS only exists for probabilistic models; missing → "N/A".
SUMMARY_COLUMNS = [
    # Layer 1 — Manifold quality (README §4.2)
    ('T(k)',         'manifold', 'trustworthiness'),
    ('C(k)',         'manifold', 'continuity'),
    ('Q_NX',         'manifold', 'q_nx'),
    ('R_NX',         'manifold', 'r_nx'),
    ('LCMC',         'manifold', 'lcmc'),
    # Layer 2 — Cluster validity (README §4.3)
    ('Silhouette',   'cluster',  'silhouette'),
    ('DBI',          'cluster',  'davies_bouldin'),
    ('CHI',          'cluster',  'calinski_harabasz'),
    ('ARI vs NBER',  'cluster',  'ari_nber'),
    ('AMI vs NBER',  'cluster',  'ami_nber'),
    ('V-Measure',    'cluster',  'v_measure_nber'),
    ('Fowlkes-Mallows', 'cluster', 'fowlkes_mallows_nber'),
    # Layer 3 — Econometric concordance (README §4.4)
    ('QPS',          'econ',     'qps_nber'),
    ('Concordance',  'econ',     'harding_pagan_ci_nber'),
    ('TP F1',        'econ',     'turning_point_f1_w3_nber'),
]

# Bonus diagnostic columns — duration baselines from §4.4 and OECD-CLI
# Bry-Boschan concordance (§4.1 third ground truth).
EXTRA_COLUMNS = [
    ('Recession Dur. Ratio', 'econ', 'duration_recession_ratio'),
    ('Expansion Dur. Ratio', 'econ', 'duration_expansion_ratio'),
    ('ARI vs OECD',     'cluster', 'ari_oecd'),
    ('AMI vs OECD',     'cluster', 'ami_oecd'),
    ('V-Measure OECD',  'cluster', 'v_measure_oecd'),
    ('Concordance OECD','econ',    'harding_pagan_ci_oecd'),
    ('TP F1 OECD',      'econ',    'turning_point_f1_w3_oecd'),
    ('QPS OECD',        'econ',    'qps_oecd'),
]


def _format_value(val, col_name):
    if val is None or pd.isna(val):
        # QPS legitimately N/A for non-probabilistic models
        return 'N/A' if col_name == 'QPS' else '—'
    return f'{val:.3f}'


def _pivot_one_run(metrics_df, columns):
    """Return {column_label: value or None} for one run's metrics_df."""
    lookup = {(row['metric_layer'], row['metric_name']): row['metric_value']
              for _, row in metrics_df.iterrows()}
    return {label: lookup.get((layer, name)) for label, layer, name in columns}


def build_summary(db_path=None, all_runs=False, include_extras=False):
    runs = DBUtils.list_runs(db_path=db_path)
    if runs.empty:
        return pd.DataFrame()

    if not all_runs:
        # Keep only the most recent run per model_name
        runs = runs.sort_values('run_id').drop_duplicates('model_name', keep='last')

    columns = SUMMARY_COLUMNS + (EXTRA_COLUMNS if include_extras else [])
    k_map = _fetch_k_map(db_path=db_path)
    rows = []
    for _, run_row in runs.iterrows():
        run_id = int(run_row['run_id'])
        metrics_df = DBUtils.get_evaluation_metrics(run_id, db_path=db_path)
        row = {'Model': run_row['model_name'], 'run_id': run_id, 'k': k_map.get(run_id)}
        row.update(_pivot_one_run(metrics_df, columns))
        rows.append(row)

    df = pd.DataFrame(rows, columns=['Model', 'run_id', 'k'] + [c[0] for c in columns])
    return df


def to_markdown(df):
    if df.empty:
        return '_No runs found._'
    fmt_df = df.copy()
    for col in df.columns:
        if col in ('Model', 'run_id'):
            fmt_df[col] = df[col].astype(str)
        elif col == 'k':
            fmt_df[col] = df[col].map(lambda v: '—' if pd.isna(v) else str(int(v)))
        else:
            fmt_df[col] = df[col].map(lambda v, c=col: _format_value(v, c))

    # Hand-roll the markdown table to avoid the `tabulate` dependency.
    cols = list(fmt_df.columns)
    widths = [max(len(c), fmt_df[c].map(len).max()) for c in cols]
    header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
    sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
    lines = [header, sep]
    for _, row in fmt_df.iterrows():
        lines.append('| ' + ' | '.join(str(row[c]).ljust(w)
                                       for c, w in zip(cols, widths)) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Aggregate evaluation metrics into the README §4.6 summary table.')
    parser.add_argument('--db', default=None, help='Path to runs.db (defaults to results/runs.db)')
    parser.add_argument('--format', choices=['markdown', 'csv'], default='markdown')
    parser.add_argument('--output', default=None,
                        help='Write to file instead of stdout.')
    parser.add_argument('--all-runs', action='store_true',
                        help='Emit one row per run instead of latest-per-model.')
    parser.add_argument('--extras', action='store_true',
                        help='Include duration ratios + AMI/V-Measure columns.')
    args = parser.parse_args()

    df = build_summary(db_path=args.db, all_runs=args.all_runs,
                       include_extras=args.extras)

    if args.format == 'csv':
        out = df.to_csv(index=False)
    else:
        out = to_markdown(df)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(out + '\n')
        print(f'[aggregate_eval] wrote {len(df)} rows to {args.output}')
    else:
        print(out)


if __name__ == '__main__':
    main()
