"""Post-hoc regime characterisation aggregator (§6.5).

Reads characterisation metrics from the DB (written by run_evaluation's Layer 4)
and formats them as:
  - Table 6 (tab:characterisation): Model | Orig-Sil | Align | Dominant group
  - Appendix C tables: top-20 discriminating features per model

Can also recompute characterisation metrics on the fly (skipping the DB lookup)
when --recompute is passed, which is useful during development.

Usage
-----
    # Use metrics already in DB (from run_evaluation --all):
    python -m src.run_characterization

    # Recompute from scratch for exemplar runs:
    python -m src.run_characterization --recompute

    # Single run:
    python -m src.run_characterization --run-id 5 --recompute

    # Restrict to exemplar runs (default) or all runs:
    python -m src.run_characterization --all-runs

    # Write CSV instead of markdown:
    python -m src.run_characterization --format csv --output results/characterization.csv
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_and_transform, load_nber_recessions
from preprocessor import preprocess_data
from db import DBUtils
from characterization import compute_all as characterize_all


RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
DEFAULT_EXEMPLARS = os.path.join(RESULTS_DIR, 'exemplars.json')


# ---- helpers ----------------------------------------------------------------

def _load_cached_embedding(run_id, results_dir=RESULTS_DIR):
    path = os.path.join(results_dir, f'run_{run_id}', 'embedding.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f"No cached embedding at {path}")
    data = np.load(path, allow_pickle=True)
    Z = data['Z']
    columns = list(data['columns']) if data['columns'].size else None
    dates = pd.DatetimeIndex([pd.Timestamp(str(d)) for d in data['dates']])
    Z_df = pd.DataFrame(Z, index=dates, columns=columns) if columns else pd.DataFrame(Z, index=dates)
    labels = data['labels']
    return Z_df, labels, dates


def _reconstruct_feature_space(run_meta):
    transformed, _ = load_and_transform()
    prep_cfg = run_meta['hyperparameters'].get('preprocessing', {})
    X_ref = preprocess_data(
        transformed,
        use_pca=False,
        winsor_sigma=prep_cfg.get('winsor_sigma', 5.0),
    )
    return transformed, X_ref


def _pull_char_metrics(run_id, db_path=None):
    """Pull stored characterisation metrics for one run from the DB."""
    df = DBUtils.get_evaluation_metrics(run_id, db_path=db_path)
    char = df[df['metric_layer'] == 'characterization']
    result = {}
    for _, row in char.iterrows():
        name = row['metric_name']
        value = row['metric_value']
        extra = json.loads(row['metric_extra']) if row['metric_extra'] else None
        result[name] = (value, extra)
    return result


def _recompute_for_run(run_id, db_path=None, results_dir=RESULTS_DIR):
    """Recompute characterisation metrics from raw data for one run_id."""
    run_meta = DBUtils.get_run_metadata(run_id, db_path=db_path)
    if run_meta is None:
        raise ValueError(f"run_id={run_id} not found in DB")

    Z_df, labels, dates = _load_cached_embedding(run_id, results_dir)
    transformed, X_ref = _reconstruct_feature_space(run_meta)
    X_ref_aligned = X_ref.loc[Z_df.index]

    nber_full = load_nber_recessions(transformed)
    nber_aligned = nber_full.loc[Z_df.index].values

    raw = characterize_all(X_ref_aligned, labels, nber_aligned, top_n=20)
    # Convert to the same (name → (value, extra)) structure used by _pull_char_metrics
    result = {}
    for (layer, name), payload in raw.items():
        if isinstance(payload, tuple):
            result[name] = payload
        else:
            result[name] = (payload, None)
    return result


# ---- Table 6 ----------------------------------------------------------------

def _format_val(v, digits=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f'{v:.{digits}f}'


def build_table6(run_ids_by_model, db_path=None, recompute=False, results_dir=RESULTS_DIR):
    """Return a DataFrame with columns [Model, Orig-Sil, Align, Dominant group].

    Parameters
    ----------
    run_ids_by_model : dict {model_name: run_id}
    recompute : bool
        If True, recompute metrics from raw data rather than reading DB.
    """
    rows = []
    for model_name, run_id in run_ids_by_model.items():
        try:
            if recompute:
                metrics = _recompute_for_run(run_id, db_path=db_path, results_dir=results_dir)
                # Also persist to DB for future fast reads
                DBUtils.save_evaluation_metrics(run_id, {
                    ('characterization', k): v for k, v in metrics.items()
                }, db_path=db_path)
            else:
                metrics = _pull_char_metrics(run_id, db_path=db_path)
                if not metrics:
                    print(f"[run_characterization] run_id={run_id} ({model_name}): "
                          f"no characterization metrics in DB; use --recompute")
                    continue

            orig_sil_val = metrics.get('orig_space_silhouette', (None, None))[0]
            align_val = metrics.get('contrast_alignment', (None, None))[0]
            dom_extra = metrics.get('dominant_group', (None, None))[1]
            dom_group = dom_extra.get('group', '—') if isinstance(dom_extra, dict) else '—'

            rows.append({
                'Model': model_name,
                'run_id': run_id,
                'Orig-Sil': orig_sil_val,
                'Align': align_val,
                'Dominant group': dom_group,
            })
        except Exception as exc:
            print(f"[run_characterization] run_id={run_id} ({model_name}) failed: {exc!r}")

    return pd.DataFrame(rows, columns=['Model', 'run_id', 'Orig-Sil', 'Align', 'Dominant group'])


def table6_to_markdown(df):
    if df.empty:
        return '_No characterisation data found. Run `python -m src.run_evaluation --all` first._'
    fmt = df.copy()
    fmt['Orig-Sil'] = df['Orig-Sil'].map(_format_val)
    fmt['Align'] = df['Align'].map(_format_val)
    fmt = fmt.drop(columns=['run_id'])
    cols = list(fmt.columns)
    widths = [max(len(c), fmt[c].astype(str).map(len).max()) for c in cols]
    header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
    sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
    lines = [header, sep]
    for _, row in fmt.iterrows():
        lines.append('| ' + ' | '.join(str(row[c]).ljust(w) for c, w in zip(cols, widths)) + ' |')
    return '\n'.join(lines)


# ---- Appendix C: top-20 features per model ----------------------------------

def build_appendix_c(run_ids_by_model, db_path=None, recompute=False, results_dir=RESULTS_DIR):
    """Return dict {model_name: pd.DataFrame of top-20 features}."""
    from characterization import FRED_MD_GROUPS, _assign_group
    out = {}
    for model_name, run_id in run_ids_by_model.items():
        try:
            if recompute:
                metrics = _recompute_for_run(run_id, db_path=db_path, results_dir=results_dir)
            else:
                metrics = _pull_char_metrics(run_id, db_path=db_path)
                if not metrics:
                    continue

            top_extra = metrics.get('top_features', (None, None))[1]
            conc_extra = metrics.get('feature_group_concentration', (None, None))[1]

            if not top_extra:
                continue

            rows = [
                {
                    'Rank': i + 1,
                    'Feature': feat,
                    'Group': _assign_group(feat),
                    'Sep. Ratio': round(val, 4),
                }
                for i, (feat, val) in enumerate(
                    sorted(top_extra.items(), key=lambda x: -x[1])
                )
            ]
            out[model_name] = pd.DataFrame(rows)
        except Exception as exc:
            print(f"[run_characterization] appendix_c run_id={run_id} ({model_name}): {exc!r}")
    return out


def appendix_c_to_markdown(tables):
    chunks = []
    for model_name, df in tables.items():
        cols = list(df.columns)
        widths = [max(len(c), df[c].astype(str).map(len).max()) for c in cols]
        header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
        sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
        lines = [f'#### {model_name} — top-20 discriminating features', '', header, sep]
        for _, row in df.iterrows():
            lines.append('| ' + ' | '.join(str(row[c]).ljust(w) for c, w in zip(cols, widths)) + ' |')
        chunks.append('\n'.join(lines))
    return '\n\n'.join(chunks)


# ---- Group concentration summary table --------------------------------------

def build_group_concentration_table(run_ids_by_model, db_path=None,
                                    recompute=False, results_dir=RESULTS_DIR):
    """Wide table: rows=models, columns=FRED-MD groups, values=fraction."""
    from characterization import FRED_MD_GROUPS
    all_groups = sorted(set(FRED_MD_GROUPS.values()) | {'Other'})
    rows = []
    for model_name, run_id in run_ids_by_model.items():
        try:
            if recompute:
                metrics = _recompute_for_run(run_id, db_path=db_path, results_dir=results_dir)
            else:
                metrics = _pull_char_metrics(run_id, db_path=db_path)
                if not metrics:
                    continue
            conc = metrics.get('feature_group_concentration', (None, None))[1] or {}
            row = {'Model': model_name}
            row.update({g: round(conc.get(g, 0.0), 3) for g in all_groups})
            rows.append(row)
        except Exception as exc:
            print(f"[run_characterization] concentration run_id={run_id}: {exc!r}")
    cols = ['Model'] + all_groups
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


# ---- Appendix D: per-regime conditional statistics --------------------------

def _per_regime_stats_for_run(run_id, db_path=None, results_dir=RESULTS_DIR,
                              top_n=None):
    """Per-FRED-MD-feature mean ± std grouped by regime label, for one run.

    If `top_n` is set, restrict to the top-N most-discriminating features by
    separation ratio (so the table stays readable for the appendix).
    """
    from characterization import separation_ratio, _assign_group

    run_meta = DBUtils.get_run_metadata(run_id, db_path=db_path)
    if run_meta is None:
        raise ValueError(f"run_id={run_id} not in DB")

    Z_df, labels, dates = _load_cached_embedding(run_id, results_dir)
    transformed, X_ref = _reconstruct_feature_space(run_meta)
    X_ref_aligned = X_ref.loc[Z_df.index]

    if top_n is not None and top_n > 0 and top_n < X_ref_aligned.shape[1]:
        sr = separation_ratio(X_ref_aligned, labels)
        keep_cols = sr.nlargest(top_n).index.tolist()
        X_ref_aligned = X_ref_aligned[keep_cols]

    df = X_ref_aligned.copy()
    df['__regime__'] = np.asarray(labels)
    means = df.groupby('__regime__').mean().T
    stds = df.groupby('__regime__').std().T

    out = pd.DataFrame({
        'Feature': means.index,
        'Group': [_assign_group(c) for c in means.index],
    })
    for regime in sorted(means.columns):
        out[f'Regime {int(regime)}'] = [
            f'{m:.3f} ± {s:.3f}' if pd.notna(s) else f'{m:.3f}'
            for m, s in zip(means[regime], stds[regime])
        ]
    return out.reset_index(drop=True)


def build_per_regime_stats(run_ids_by_model, db_path=None,
                           results_dir=RESULTS_DIR, top_n=None):
    """Return dict {model_name: pd.DataFrame} of per-regime conditional stats."""
    out = {}
    for model_name, run_id in run_ids_by_model.items():
        try:
            out[model_name] = _per_regime_stats_for_run(
                run_id, db_path=db_path, results_dir=results_dir, top_n=top_n)
        except Exception as exc:
            print(f"[run_characterization] per_regime_stats run_id={run_id} "
                  f"({model_name}): {exc!r}")
    return out


def per_regime_stats_to_markdown(tables):
    chunks = []
    for model_name, df in tables.items():
        if df.empty:
            chunks.append(f'#### {model_name}\n\n_No data._')
            continue
        cols = list(df.columns)
        widths = [max(len(c), df[c].astype(str).map(len).max()) for c in cols]
        header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
        sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
        lines = [
            f'#### {model_name} — per-regime conditional statistics '
            f'(mean ± std, scaled FRED-MD space)',
            '', header, sep,
        ]
        for _, row in df.iterrows():
            lines.append('| ' + ' | '.join(str(row[c]).ljust(w)
                                            for c, w in zip(cols, widths)) + ' |')
        chunks.append('\n'.join(lines))
    return '\n\n'.join(chunks)


def per_regime_stats_to_csv(tables):
    parts = []
    for model_name, df in tables.items():
        parts.append(f'# {model_name}')
        parts.append(df.to_csv(index=False).strip() if not df.empty else '_No data._')
    return '\n\n'.join(parts)


# ---- run_id resolution ------------------------------------------------------

def _resolve_run_ids(args, db_path):
    """Return dict {model_name: run_id} based on CLI args."""
    if args.run_id is not None:
        run_meta = DBUtils.get_run_metadata(args.run_id, db_path=db_path)
        if run_meta is None:
            raise ValueError(f"run_id={args.run_id} not in DB")
        return {run_meta['model_name']: args.run_id}

    if args.all_runs:
        runs = DBUtils.list_runs(db_path=db_path)
        if runs.empty:
            return {}
        # Keep last run per model for a clean "one row per model" table
        runs = runs.sort_values('run_id')
        last = runs.drop_duplicates('model_name', keep='last')
        return dict(zip(last['model_name'], last['run_id'].astype(int)))

    # Default: exemplar runs
    if not os.path.exists(args.exemplars):
        print(f"[run_characterization] exemplars.json not found at {args.exemplars}; "
              f"run `python -m src.select_exemplar` first, or pass --all-runs.")
        return {}
    with open(args.exemplars) as f:
        exemplars = json.load(f)
    return {model: info['run_id'] for model, info in exemplars.items()}


# ---- main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate post-hoc regime characterisation tables (§6.5).')
    parser.add_argument('--run-id', type=int, default=None,
                        help='Characterise a single run_id.')
    parser.add_argument('--all-runs', action='store_true',
                        help='Use last run per model instead of exemplars.')
    parser.add_argument('--exemplars', default=DEFAULT_EXEMPLARS,
                        help=f'Path to exemplars.json (default: {DEFAULT_EXEMPLARS}).')
    parser.add_argument('--recompute', action='store_true',
                        help='Recompute metrics from raw data (ignores DB cache).')
    parser.add_argument('--appendix-c', action='store_true',
                        help='Also print per-model top-20 feature tables (Appendix C).')
    parser.add_argument('--group-concentration', action='store_true',
                        help='Also print feature-group concentration wide table.')
    parser.add_argument('--per-regime-stats', action='store_true',
                        help='Also print per-regime mean ± std for every FRED-MD '
                             'indicator (Appendix D). One table per model.')
    parser.add_argument('--per-regime-top-n', type=int, default=None,
                        help='With --per-regime-stats: restrict to top-N most '
                             'discriminating features by separation ratio '
                             '(default: include all features).')
    parser.add_argument('--format', choices=['markdown', 'csv'], default='markdown')
    parser.add_argument('--output', default=None,
                        help='Write to file instead of stdout.')
    parser.add_argument('--db', default=None)
    parser.add_argument('--results-dir', default=RESULTS_DIR)
    args = parser.parse_args()

    run_ids = _resolve_run_ids(args, db_path=args.db)
    if not run_ids:
        print('[run_characterization] No runs to process.')
        return

    print(f'[run_characterization] Processing {len(run_ids)} model(s): {list(run_ids.keys())}')

    table6 = build_table6(run_ids, db_path=args.db,
                          recompute=args.recompute, results_dir=args.results_dir)

    sections = []

    if args.format == 'csv':
        sections.append(table6.to_csv(index=False))
    else:
        sections.append('### Table 6 — Post-hoc regime characterisation (§6.5)\n')
        sections.append(table6_to_markdown(table6))

    if args.appendix_c:
        app_tables = build_appendix_c(run_ids, db_path=args.db,
                                      recompute=args.recompute, results_dir=args.results_dir)
        if args.format == 'csv':
            for model_name, df in app_tables.items():
                sections.append(f'\n# {model_name}')
                sections.append(df.to_csv(index=False))
        else:
            sections.append('\n\n### Appendix C — Top-20 discriminating features per model\n')
            sections.append(appendix_c_to_markdown(app_tables))

    if args.per_regime_stats:
        prs_tables = build_per_regime_stats(
            run_ids, db_path=args.db, results_dir=args.results_dir,
            top_n=args.per_regime_top_n)
        if args.format == 'csv':
            sections.append('\n# Per-regime conditional statistics (Appendix D)')
            sections.append(per_regime_stats_to_csv(prs_tables))
        else:
            sections.append('\n\n### Appendix D — Per-regime conditional statistics\n')
            sections.append(per_regime_stats_to_markdown(prs_tables))

    if args.group_concentration:
        gc_table = build_group_concentration_table(
            run_ids, db_path=args.db, recompute=args.recompute, results_dir=args.results_dir)
        if args.format == 'csv':
            sections.append('\n# Feature-group concentration')
            sections.append(gc_table.to_csv(index=False))
        else:
            sections.append('\n\n### Feature-group concentration (fraction of top-20 features per group)\n')
            if not gc_table.empty:
                # Simple markdown table
                cols = list(gc_table.columns)
                widths = [max(len(c), gc_table[c].astype(str).map(len).max()) for c in cols]
                header = '| ' + ' | '.join(c.ljust(w) for c, w in zip(cols, widths)) + ' |'
                sep = '|' + '|'.join('-' * (w + 2) for w in widths) + '|'
                lines = [header, sep]
                for _, row in gc_table.iterrows():
                    lines.append('| ' + ' | '.join(str(row[c]).ljust(w)
                                                    for c, w in zip(cols, widths)) + ' |')
                sections.append('\n'.join(lines))

    out = '\n'.join(sections)

    if args.output:
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(out + '\n')
        print(f'[run_characterization] wrote {args.output}')
    else:
        print(out)


if __name__ == '__main__':
    main()
