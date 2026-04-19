"""
Visualization tools for evaluating and understanding the regime clustering experiments.

Usage:
    # Compare all models using exemplar runs (multi-seed-aware)
    python -m src.run_visualizations --compare

    # Plot a specific run_id directly
    python -m src.run_visualizations --run-id 1

    # Plot the exemplar run for a specific model
    python -m src.run_visualizations --exemplar MixtureVAE

    # Plot the exemplar run for every model
    python -m src.run_visualizations --all-exemplars
"""
import os
import sys
import sqlite3
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# Ensure src is in the python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_and_transform, load_nber_recessions
from db.DBUtils import DB_PATH
from select_exemplar import select_exemplars

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))


def get_db_connection(db_path=None):
    if db_path is None:
        db_path = DB_PATH
    return sqlite3.connect(db_path)


def load_run_data(run_id, results_dir=None):
    """Load the raw embedding, labels, and dates for a given run ID."""
    if results_dir is None:
        results_dir = RESULTS_DIR
    
    embedding_path = os.path.join(results_dir, f'run_{run_id}', 'embedding.npz')
    if not os.path.exists(embedding_path):
        raise FileNotFoundError(f"Embedding file not found for run {run_id} at {embedding_path}")
        
    data = np.load(embedding_path, allow_pickle=True)
    dates = pd.DatetimeIndex([pd.Timestamp(str(d)) for d in data['dates']])
    
    # Z can be varied dimensions, handle gracefully
    Z = data['Z']
    labels = data['labels']
    try:
        probs = data['probs'] if data['probs'].size else None
    except:
        probs = None
        
    return Z, labels, probs, dates


def plot_embedding(run_id, db_path=None, results_dir=None):
    """Plot a 2D scatter of the latent space embedding colored by cluster assignment."""
    print(f"Plotting embedding for run {run_id}...")
    Z, labels, probs, dates = load_run_data(run_id, results_dir)
    
    # Fetch Model Name for title
    conn = get_db_connection(db_path)
    model_name_row = conn.execute(
        "SELECT m.model_name FROM runs r JOIN model_configs m ON r.model_config_id = m.model_config_id WHERE r.run_id = ?",
        (run_id,)
    ).fetchone()
    model_name = model_name_row[0] if model_name_row else 'Unknown Model'
    conn.close()

    plt.figure(figsize=(10, 8))
    
    if Z.shape[1] >= 2:
        scatter = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap='Set1', s=15, alpha=0.7)
        plt.xlabel('Component 1 (or Latent Dim 1)')
        plt.ylabel('Component 2 (or Latent Dim 2)')
    else:
        scatter = plt.scatter(Z[:, 0], np.zeros_like(Z[:, 0]), c=labels, cmap='Set1', s=15, alpha=0.7)
        plt.xlabel('Component 1 (or Latent Dim 1)')
        plt.yticks([])

    plt.title(f'Latent Manifold Embedding ({model_name} - Run {run_id})')
    plt.colorbar(scatter, label='Regime/Cluster Label', ticks=np.unique(labels))
    plt.tight_layout()
    plt.show()


def plot_regime_timeline(run_id, db_path=None, results_dir=None):
    """Plot the regime assignments over time with shaded NBER recession backgrounds."""
    print(f"Plotting regime timeline for run {run_id}...")
    Z, labels, probs, dates = load_run_data(run_id, results_dir)
    
    conn = get_db_connection(db_path)
    model_name_row = conn.execute(
        "SELECT m.model_name FROM runs r JOIN model_configs m ON r.model_config_id = m.model_config_id WHERE r.run_id = ?",
        (run_id,)
    ).fetchone()
    model_name = model_name_row[0] if model_name_row else 'Unknown Model'
    conn.close()

    # Need NBER recessions 
    df, tcodes = load_and_transform()
    nber = load_nber_recessions(df)
    
    # Align NBER to the embedding dates
    nber_aligned = nber.loc[dates]

    plt.figure(figsize=(15, 4))
    
    # Plot assigned regimes
    plt.step(dates, labels, where='post', label='Predicted Regime', color='blue', linewidth=2)
    
    # Shade NBER recessions
    active_recession = False
    start_date = None
    for date, is_rec in nber_aligned.items():
        if is_rec and not active_recession:
            active_recession = True
            start_date = date
        elif not is_rec and active_recession:
            active_recession = False
            plt.axvspan(start_date, date, color='grey', alpha=0.3, lw=0)
            start_date = None
            
    # Catch trailing recession
    if active_recession and start_date is not None:
        plt.axvspan(start_date, nber_aligned.index[-1], color='grey', alpha=0.3, lw=0)
        
    # Dummy plot simply for legend of the shading
    plt.axvspan(dates[0], dates[0], color='grey', alpha=0.3, label='NBER Recession')

    plt.title(f'Historical Regime Classification ({model_name} - Run {run_id})')
    plt.xlabel('Date')
    plt.ylabel('Regime Label')
    plt.yticks(np.unique(labels))
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()


def plot_regime_frequencies(run_id, db_path=None, results_dir=None):
    """Plot the percentage distribution of each predicted cluster."""
    print(f"Plotting regime frequencies for run {run_id}...")
    Z, labels, probs, dates = load_run_data(run_id, results_dir)
    
    # Count frequencies
    unique_labels, counts = np.unique(labels, return_counts=True)
    percentages = (counts / len(labels)) * 100
    
    plt.figure(figsize=(8, 5))
    bar_plot = sns.barplot(x=unique_labels, y=percentages, palette='Set2')
    
    plt.title(f'Cluster Utilization Frequencies (Run {run_id})')
    plt.xlabel('Assigned Regime Label')
    plt.ylabel('Percentage of Time Spent in Regime (%)')
    
    # Add percentage text on top of bars
    for i, p in enumerate(percentages):
        bar_plot.annotate(f'{p:.1f}%', (i, p), ha='center', va='bottom', fontsize=10)
        
    plt.tight_layout()
    plt.show()


def plot_time_series_clustering(run_id, db_path=None, results_dir=None):
    """Plot the state probabilities over time as a stackplot."""
    print(f"Plotting time series clustering probabilities for run {run_id}...")
    Z, labels, probs, dates = load_run_data(run_id, results_dir)
    
    if probs is None or probs.size == 0 or len(probs.shape) != 2:
        # Fallback for non-probabilistic models: convert hard labels to one-hot
        unique_labels = np.sort(np.unique(labels))
        label_to_pos = {label: i for i, label in enumerate(unique_labels)}
        probs = np.zeros((len(labels), len(unique_labels)), dtype=float)
        for i, label in enumerate(labels):
            probs[i, label_to_pos[label]] = 1.0
        print("Probabilities not available; using one-hot encoded hard regime assignments.")
        
    conn = get_db_connection(db_path)
    model_name_row = conn.execute(
        "SELECT m.model_name FROM runs r JOIN model_configs m ON r.model_config_id = m.model_config_id WHERE r.run_id = ?",
        (run_id,)
    ).fetchone()
    model_name = model_name_row[0] if model_name_row else 'Unknown Model'
    conn.close()

    n_components = probs.shape[1]
    state_df = pd.DataFrame(
        probs,
        columns=[f"Regime {i}" for i in range(n_components)],
        index=dates
    )

    plt.figure(figsize=(15, 6))
    plt.stackplot(dates, *state_df.T.values, labels=state_df.columns, alpha=0.8)
    plt.xlabel('Date')
    plt.ylabel('Probability')
    plt.title(f'State Probabilities Over Time ({model_name} - Run {run_id})')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.show()


def plot_minmax_heatmap(run_id, db_path=None, results_dir=None):
    """Plot min-max normalized regime statistics for key economic indicators."""
    print(f"Plotting min-max heatmap for run {run_id}...")
    Z, labels, probs, dates = load_run_data(run_id, results_dir)
    
    conn = get_db_connection(db_path)
    model_name_row = conn.execute(
        "SELECT m.model_name FROM runs r JOIN model_configs m ON r.model_config_id = m.model_config_id WHERE r.run_id = ?",
        (run_id,)
    ).fetchone()
    model_name = model_name_row[0] if model_name_row else 'Unknown Model'
    conn.close()

    # Load transformed data directly from the project's data folder.
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'data', 'fred_md', 'current.csv')
    )
    df, _ = load_and_transform(filepath=data_path)

    # Align to run dates and drop any unmatched timestamps.
    common_dates = df.index.intersection(dates)
    if common_dates.empty:
        print("No overlapping dates between run output and transformed data.")
        return
    if len(common_dates) < len(dates):
        print(f"Date alignment dropped {len(dates) - len(common_dates)} unmatched timestamps.")
    df_aligned = df.loc[common_dates].copy()
    labels_aligned = pd.Series(labels, index=dates).loc[common_dates].values
    
    # List of key indicators
    key_indicators = ['RPI', 'UNRATE', 'FEDFUNDS', 'CPIAUCSL', 'S&P 500']
    available_indicators = [col for col in key_indicators if col in df_aligned.columns]
    
    if not available_indicators:
        print("No key indicators found in the dataset for min-max heatmap.")
        return

    df_aligned['Regime'] = labels_aligned
    regime_summary = df_aligned.groupby('Regime')[available_indicators].mean()
    
    # Min-max normalization
    denom = regime_summary.max() - regime_summary.min()
    # Replace 0 denominators with 1e-10 to prevent NaN
    denom = denom.replace(0, 1e-10)
    regime_summary_norm = (regime_summary - regime_summary.min()) / denom
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        regime_summary_norm.T, 
        annot=False,
        cmap='YlGnBu', 
        fmt='.2f',
        linewidths=.5,
        cbar_kws={'label': 'Normalized Value'}
    )

    # Manual annotations avoid seaborn/matplotlib backend issues where not all
    # annotation texts render in some environments.
    values = regime_summary_norm.T.to_numpy(dtype=float)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            txt_color = 'white' if v >= 0.6 else '#222222'
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha='center', va='center', color=txt_color, fontsize=10)

    plt.title(f'Min-Max Normalized Regime Statistics ({model_name} - Run {run_id})', fontsize=14, pad=20)
    plt.xlabel('Regime', fontsize=12)
    plt.ylabel('FRED Statistic', fontsize=12)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_model_comparison(db_path=None, k=None):
    """Plot a 2x2 grid comparing ARI, Trustworthiness, Silhouette, and QPS across models.

    `k` is forwarded to select_exemplars — scalar int pins every model at that K,
    a dict (e.g. {'PCA+GMM': 3, 'GaussianHMM': 5}) pins per model.
    """
    print("Plotting model comparison across metrics...")
    conn = get_db_connection(db_path)
    
    query = """
    SELECT 
        m.model_name,
        r.run_id,
        e_ari.metric_value as nber_ari,
        e_trust.metric_value as trustworthiness,
        e_sil.metric_value as silhouette,
        e_qps.metric_value as qps
    FROM runs r
    JOIN model_configs m ON r.model_config_id = m.model_config_id
    LEFT JOIN results_evaluation e_ari 
        ON r.run_id = e_ari.run_id AND e_ari.metric_name = 'ari_nber' AND e_ari.metric_layer = 'cluster'
    LEFT JOIN results_evaluation e_trust 
        ON r.run_id = e_trust.run_id AND e_trust.metric_name = 'trustworthiness' AND e_trust.metric_layer = 'manifold'
    LEFT JOIN results_evaluation e_sil
        ON r.run_id = e_sil.run_id AND e_sil.metric_name = 'silhouette' AND e_sil.metric_layer = 'cluster'
    LEFT JOIN results_evaluation e_qps
        ON r.run_id = e_qps.run_id AND e_qps.metric_name = 'qps_nber' AND e_qps.metric_layer = 'econ'
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()

    if df.empty or df['nber_ari'].isna().all():
        print("No evaluation data found in the database. Ensure runs have been evaluated.")
        return

    # Pick one exemplar run_id per model using the agreed selection rules
    # (silhouette for KMeans-family, BIC for GMM/HMM, ELBO for VAE). This
    # replaces the old "latest run" heuristic, which was wrong in multi-seed
    # world — a later seed is not the same as a better seed.
    exemplars = select_exemplars(db_path=db_path or DB_PATH, k=k)
    exemplar_run_ids = {name: info['run_id'] for name, info in exemplars.items()}
    if exemplar_run_ids:
        latest_runs = df[df['run_id'].isin(exemplar_run_ids.values())].copy()
        # If a model has an exemplar but no evaluation row yet, fall back to
        # whatever the DB has so the plot is not silently missing a model.
        missing = set(exemplar_run_ids.values()) - set(latest_runs['run_id'])
        if missing:
            print(f"[compare] warning: exemplars {sorted(missing)} have no "
                  f"evaluation rows — plotting the most recent run for those models instead.")
            fallback = (df[~df['model_name'].isin(latest_runs['model_name'])]
                        .sort_values('run_id', ascending=False)
                        .drop_duplicates(subset=['model_name']))
            latest_runs = pd.concat([latest_runs, fallback], ignore_index=True)
    else:
        # No exemplars (e.g. brand new DB) — preserve the old behavior.
        latest_runs = df.sort_values('run_id', ascending=False).drop_duplicates(subset=['model_name'])
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # 1. ARI against NBER
    df_ari = latest_runs.dropna(subset=['nber_ari']).sort_values('nber_ari', ascending=False)
    sns.barplot(x='nber_ari', y='model_name', data=df_ari, ax=axes[0, 0], palette='viridis')
    axes[0, 0].set_title('Clustering Validity: NBER Concordance (ARI)')
    axes[0, 0].set_xlabel('Adjusted Rand Index (ARI - Higher is better)')
    axes[0, 0].set_ylabel('')
    
    # 2. Trustworthiness T(15)
    df_trust = latest_runs.dropna(subset=['trustworthiness']).sort_values('trustworthiness', ascending=False)
    if not df_trust.empty:
        sns.barplot(x='trustworthiness', y='model_name', data=df_trust, ax=axes[0, 1], palette='magma')
        axes[0, 1].set_title('Manifold Quality: Trustworthiness (k=15)')
        axes[0, 1].set_xlabel('Trustworthiness (Higher is better)')
        axes[0, 1].set_ylabel('')
        axes[0, 1].set_xlim(0, 1.05)

    # 3. Silhouette Score
    df_sil = latest_runs.dropna(subset=['silhouette']).sort_values('silhouette', ascending=False)
    if not df_sil.empty:
        sns.barplot(x='silhouette', y='model_name', data=df_sil, ax=axes[1, 0], palette='coolwarm')
        axes[1, 0].set_title('Internal Cluster Validity: Silhouette Score')
        axes[1, 0].set_xlabel('Silhouette Coefficient (Higher is better)')
        axes[1, 0].set_ylabel('')

    # 4. QPS Score
    df_qps = latest_runs.dropna(subset=['qps']).sort_values('qps', ascending=True)
    if not df_qps.empty:
        sns.barplot(x='qps', y='model_name', data=df_qps, ax=axes[1, 1], palette='crest')
        axes[1, 1].set_title('Econometric Error vs NBER: QPS Score')
        axes[1, 1].set_xlabel('Quadratic Probability Score (Lower is better)')
        axes[1, 1].set_ylabel('')

    plt.tight_layout()
    plt.show()


def _plot_run(run_id):
    try:
        plot_embedding(run_id)
        plot_regime_timeline(run_id)
        plot_regime_frequencies(run_id)
        plot_time_series_clustering(run_id)
        plot_minmax_heatmap(run_id)
    except Exception as e:
        print(f"Failed to plot run {run_id}: {e}")


def _parse_k_per_model(spec):
    """Parse '--k-per-model "PCA+GMM=3,GaussianHMM=5"' into a dict."""
    if not spec:
        return None
    out = {}
    for item in spec.split(','):
        item = item.strip()
        if not item:
            continue
        name, _, val = item.rpartition('=')
        out[name.strip()] = int(val.strip())
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize Regime Clustering Experiments")
    parser.add_argument('--run-id', type=int, help="Plot embedding and timeline for a specific run ID")
    parser.add_argument('--compare', action='store_true',
                        help="Plot evaluation metrics comparison across all models (uses exemplar runs)")
    parser.add_argument('--exemplar', default=None,
                        help="Plot the exemplar run for this model_name (e.g. MixtureVAE)")
    parser.add_argument('--all-exemplars', action='store_true',
                        help="Plot every exemplar run — one model at a time")
    parser.add_argument('--k', type=int, default=None,
                        help="Pin every model's exemplar to runs at this K.")
    parser.add_argument('--k-per-model', default=None,
                        help='Per-model K pins, e.g. "PCA+GMM=3,GaussianHMM=5". '
                             'Overrides --k for named models.')

    args = parser.parse_args()

    # Per-model spec wins if both are given; falls back to the scalar --k.
    k_filter = _parse_k_per_model(args.k_per_model) or args.k

    if args.compare:
        plot_model_comparison(k=k_filter)

    if args.exemplar is not None:
        picks = select_exemplars(only_model=args.exemplar, k=k_filter)
        if args.exemplar not in picks:
            print(f"No exemplar found for model {args.exemplar!r}"
                  + (f" at k={k_filter}" if k_filter is not None else "")
                  + f". Check spelling; known models: {list(picks.keys())}")
        else:
            info = picks[args.exemplar]
            print(f"[exemplar] {args.exemplar} -> run_id={info['run_id']} "
                  f"(k={info.get('k')}, {info['metric']}={info['value']:.6g})")
            _plot_run(info['run_id'])

    if args.all_exemplars:
        picks = select_exemplars(k=k_filter)
        if not picks:
            print("No exemplars available.")
        else:
            for name, info in picks.items():
                print(f"\n=== {name} (run_id={info['run_id']}, "
                      f"k={info.get('k')}, {info['metric']}={info['value']:.6g}) ===")
                _plot_run(info['run_id'])

    if args.run_id is not None:
        _plot_run(args.run_id)
            
    if not args.compare and args.run_id is None:
        parser.print_help()
