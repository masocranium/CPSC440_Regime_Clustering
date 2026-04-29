"""Aggregate per-run evaluation metrics into the README §4.6 summary table.

Pulls metrics from `results_evaluation`, joins model names from `model_configs`,
and pivots into one row per model with the columns specified in README §4.6:

    | Model | T(k) | C(k) | Silhouette | DBI | ARI vs NBER | QPS | Concordance | TP F1 |

When multiple runs exist for the same model (e.g., multi-seed evaluation), the
default is to aggregate as `mean ± std` across runs; `--latest` falls back to
the last run per model.

Usage
-----
    python -m src.aggregate_eval                     # markdown, aggregated across seeds
    python -m src.aggregate_eval --format csv --output results/summary.csv
    python -m src.aggregate_eval --all-runs          # one row per run
    python -m src.aggregate_eval --split             # emit two tables (unsup + supervised)
    python -m src.aggregate_eval --k-sensitivity     # pivot by (model, n_regimes)
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from db import DBUtils


# Models that use class labels (recession indicators) during fitting.
# These are "supervised" and should live in a separate table to avoid being
# compared directly against fully unsupervised clustering baselines.
SUPERVISED_MODELS = {'LDA+KMeans', 'QDA+KMeans'}


# Models that use class labels (recession indicators) during fitting.
# These are "supervised" and should live in a separate table to avoid being
# compared directly against fully unsupervised clustering baselines.
SUPERVISED_MODELS = {'LDA+KMeans', 'QDA+KMeans'}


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
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return 'N/A' if col_name == 'QPS' else '—'
    if isinstance(val, str):
        return val
    return f'{val:.3f}'


def _format_mean_std(mean, std, col_name):
    """Format 'mean ± std' or fall back to '—' if both are null."""
    if (mean is None or pd.isna(mean)) and (std is None or pd.isna(std)):
        return 'N/A' if col_name == 'QPS' else '—'
    if mean is None or pd.isna(mean):
        return '—'
    if std is None or pd.isna(std) or std == 0:
        return f'{mean:.3f}'
    return f'{mean:.3f} ± {std:.3f}'


def _pivot_one_run(metrics_df, columns):
    """Return {column_label: value or None} for one run's metrics_df."""
    lookup = {(row['metric_layer'], row['metric_name']): row['metric_value']
              for _, row in metrics_df.iterrows()}
    return {label: lookup.get((layer, name)) for label, layer, name in columns}


def _collect_rows(db_path, all_runs, columns):
    """One numeric row per run (no formatting, no aggregation)."""
    runs = DBUtils.list_runs(db_path=db_path)
    if runs.empty:
        return pd.DataFrame()

    if not all_runs:
        # Single-row mode: keep last run per (model, hyperparameter_hash)
        runs = runs.sort_values('run_id')

    k_map = _fetch_k_map(db_path=db_path)
    rows = []
    for _, run_row in runs.iterrows():
        run_id = int(run_row['run_id'])
        metrics_df = DBUtils.get_evaluation_metrics(run_id, db_path=db_path)
        row = {'Model': run_row['model_name'], 'run_id': run_id, 'k': k_map.get(run_id)}
        row.update(_pivot_one_run(metrics_df, columns))
        rows.append(row)

    return pd.DataFrame(rows, columns=['Model', 'run_id'] + [c[0] for c in columns])


def build_summary(db_path=None, all_runs=False, include_extras=False,
                  aggregate=True, latest=False):
    """Main summary builder.

    Parameters
    ----------
    all_runs : bool
        Return one row per run (ignores `aggregate`/`latest`).
    aggregate : bool
        When True (default), collapse runs of the same model into mean ± std.
    latest : bool
        Keep only the latest run per model (no aggregation). Overrides aggregate.
    """
    columns = SUMMARY_COLUMNS + (EXTRA_COLUMNS if include_extras else [])
    df = _collect_rows(db_path, all_runs=True, columns=columns)
    if df.empty:
        return df

    if all_runs:
        return df

    if latest:
        return df.sort_values('run_id').drop_duplicates('Model', keep='last')

    if aggregate:
        return _aggregate_numeric(df, [c[0] for c in columns])

    # Fallback: latest per model
    return df.sort_values('run_id').drop_duplicates('Model', keep='last')


def _aggregate_numeric(df, metric_cols):
    """Collapse per-run rows into mean/std rows keyed by model.

    Keeps a `n_seeds` column so downstream formatting can say `(N=10)`.
    For each metric column `M`, emits `M_mean` and `M_std` numeric columns.
    """
    out_rows = []
    for model, grp in df.groupby('Model'):
        numeric = grp[metric_cols].apply(pd.to_numeric, errors='coerce')
        row = {'Model': model, 'n_seeds': len(grp)}
        for col in metric_cols:
            vals = numeric[col].dropna()
            if len(vals) == 0:
                row[f'{col}_mean'] = np.nan
                row[f'{col}_std'] = np.nan
            else:
                row[f'{col}_mean'] = float(vals.mean())
                row[f'{col}_std'] = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
        out_rows.append(row)

    ordered = ['Model', 'n_seeds']
    for col in metric_cols:
        ordered.extend([f'{col}_mean', f'{col}_std'])
    return pd.DataFrame(out_rows, columns=ordered)


def split_supervised(df):
    """Return (unsupervised_df, supervised_df) based on SUPERVISED_MODELS."""
    sup_mask = df['Model'].isin(SUPERVISED_MODELS)
    return df.loc[~sup_mask].reset_index(drop=True), df.loc[sup_mask].reset_index(drop=True)


def to_markdown(df, title=None):
    """Format a summary frame as a markdown table.

    Handles both per-run frames (raw numeric columns) and aggregated frames
    (paired `_mean`/`_std` columns) transparently.
    """
    if df.empty:
        body = '_No runs found._'
        return f'### {title}\n\n{body}' if title else body

    fmt_df = pd.DataFrame()
    fmt_df['Model'] = df['Model'].astype(str)
    if 'run_id' in df.columns:
        fmt_df['run_id'] = df['run_id'].astype(str)
    if 'n_seeds' in df.columns:
        fmt_df['N'] = df['n_seeds'].astype(int).astype(str)

    # Identify which columns are mean/std pairs vs raw
    mean_cols = [c for c in df.columns if c.endswith('_mean')]
    if mean_cols:
        for mc in mean_cols:
            base = mc[:-5]
            sc = f'{base}_std'
            fmt_df[base] = [
                _format_mean_std(df[mc].iloc[i], df[sc].iloc[i] if sc in df else None, base)
                for i in range(len(df))
            ]
    else:
        for col in df.columns:
            if col in ('Model', 'run_id', 'n_seeds'):
                continue
            fmt_df[col] = df[col].map(lambda v, c=col: _format_value(v, c))

    cols = list(fmt_df.columns)
    widths = [max(len(c), fmt_df[c].astype(str).map(len).max()) for c in cols]
    header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
    sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
    lines = [header, sep]
    for _, row in fmt_df.iterrows():
        lines.append('| ' + ' | '.join(str(row[c]).ljust(w)
                                       for c, w in zip(cols, widths)) + ' |')
    body = '\n'.join(lines)
    return f'### {title}\n\n{body}' if title else body


# ---- K-sensitivity table ---------------------------------------------------

def _infer_n_regimes(run_id, db_path=None):
    """Resolve the number of regimes for a run by checking (in order):
    results_gmm.n_components, results_spectral_hmm.n_clusters, then the
    distinct labels in regime_sequences.
    """
    conn = DBUtils.get_connection(db_path)
    cur = conn.cursor()
    for table, col in (
        ('results_gmm', 'n_components'),
        ('results_spectral_hmm', 'n_clusters'),
        ('results_lda', 'best_k'),
        ('results_qda', 'best_k'),
        ('results_mixture_vae', 'n_clusters'),
    ):
        try:
            cur.execute(f"SELECT {col} FROM {table} WHERE run_id=?", (run_id,))
            row = cur.fetchone()
            if row and row[0] is not None:
                conn.close()
                return int(row[0])
        except Exception:
            continue
    cur.execute(
        "SELECT COUNT(DISTINCT predicted_regime) FROM regime_sequences WHERE run_id=?",
        (run_id,))
    row = cur.fetchone()
    conn.close()
    return int(row[0]) if row and row[0] else None


def build_k_sensitivity(db_path=None, metric_labels=('Silhouette', 'ARI vs NBER',
                                                     'ARI vs OECD', 'TP F1')):
    """Pivot table: rows = models, columns = k ∈ {2,3,4,5,...}, values = metric.

    Uses existing runs — no new experiments are triggered. If the DB holds
    multiple runs of the same model at the same k (e.g., multiple seeds),
    the metric is averaged.
    """
    df = _collect_rows(db_path, all_runs=True, columns=SUMMARY_COLUMNS)
    if df.empty:
        return {label: df for label in metric_labels}

    df['k'] = [_infer_n_regimes(int(r), db_path=db_path) for r in df['run_id']]
    out = {}
    for label in metric_labels:
        if label not in df.columns:
            continue
        vals = df[['Model', 'k', label]].copy()
        vals[label] = pd.to_numeric(vals[label], errors='coerce')
        pivot = (vals.dropna(subset=['k'])
                     .groupby(['Model', 'k'])[label].mean()
                     .reset_index())
        if pivot.empty:
            out[label] = pivot
            continue
        wide = pivot.pivot(index='Model', columns='k', values=label).reset_index()
        wide.columns = ['Model'] + [f'k={int(c)}' for c in wide.columns if c != 'Model']
        out[label] = wide
    return out


def k_sensitivity_to_markdown(tables):
    """Render the dict returned by build_k_sensitivity as stacked markdown."""
    chunks = []
    for label, df in tables.items():
        if df.empty:
            chunks.append(f'### K-sensitivity: {label}\n\n_No runs available._')
            continue
        fmt = df.copy()
        for col in fmt.columns:
            if col == 'Model':
                fmt[col] = fmt[col].astype(str)
            else:
                fmt[col] = fmt[col].map(lambda v: '—' if pd.isna(v) else f'{v:.3f}')
        cols = list(fmt.columns)
        widths = [max(len(c), fmt[c].astype(str).map(len).max()) for c in cols]
        header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
        sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
        lines = [f'### K-sensitivity: {label}', '', header, sep]
        for _, row in fmt.iterrows():
            lines.append('| ' + ' | '.join(str(row[c]).ljust(w)
                                           for c, w in zip(cols, widths)) + ' |')
        chunks.append('\n'.join(lines))
    return '\n\n'.join(chunks)


def main():
    parser = argparse.ArgumentParser(
        description='Aggregate evaluation metrics into the README §4.6 summary table.')
    parser.add_argument('--db', default=None, help='Path to runs.db (defaults to results/runs.db)')
    parser.add_argument('--format', choices=['markdown', 'csv'], default='markdown')
    parser.add_argument('--output', default=None,
                        help='Write to file instead of stdout.')
    parser.add_argument('--all-runs', action='store_true',
                        help='Emit one row per run instead of aggregated.')
    parser.add_argument('--latest', action='store_true',
                        help='Keep only the last run per model (no aggregation).')
    parser.add_argument('--no-aggregate', action='store_true',
                        help='Disable mean ± std aggregation across seeds.')
    parser.add_argument('--extras', action='store_true',
                        help='Include duration ratios + AMI/V-Measure columns.')
    parser.add_argument('--split', action='store_true',
                        help='Emit two tables: unsupervised and supervised ceilings.')
    parser.add_argument('--k-sensitivity', action='store_true',
                        help='Emit per-k pivot tables instead of the main summary.')
    args = parser.parse_args()

    if args.k_sensitivity:
        tables = build_k_sensitivity(db_path=args.db)
        if args.format == 'csv':
            parts = []
            for label, df in tables.items():
                parts.append(f'# {label}')
                parts.append(df.to_csv(index=False).strip())
            out = '\n\n'.join(parts)
        else:
            out = k_sensitivity_to_markdown(tables)
    else:
        df = build_summary(db_path=args.db, all_runs=args.all_runs,
                           include_extras=args.extras,
                           aggregate=not args.no_aggregate,
                           latest=args.latest)

        if args.split:
            unsup, sup = split_supervised(df)
            if args.format == 'csv':
                # CSV mode: write two files side by side with a section separator.
                out = ('# unsupervised\n' + unsup.to_csv(index=False).strip() +
                       '\n\n# supervised\n' + sup.to_csv(index=False).strip())
            else:
                out = (to_markdown(unsup, title='Unsupervised clustering') +
                       '\n\n' +
                       to_markdown(sup, title='Supervised ceiling (LDA/QDA)'))
        else:
            if args.format == 'csv':
                out = df.to_csv(index=False)
            else:
                out = to_markdown(df)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(out + '\n')
        print(f'[aggregate_eval] wrote output to {args.output}')
    else:
        print(out)


if __name__ == '__main__':
    main()
