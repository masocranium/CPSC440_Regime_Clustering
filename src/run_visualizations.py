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
import json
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


def _compute_regime_minmax(df_aligned, labels_aligned, indicators):
    """Per-regime mean of `indicators`, min-max normalized per feature.

    Returns a DataFrame indexed by regime label (sorted), columns=indicators,
    values in [0, 1]. Empty DataFrame if `indicators` is empty.
    """
    if not indicators:
        return pd.DataFrame()
    df = df_aligned[indicators].copy()
    df['__regime__'] = labels_aligned
    regime_summary = df.groupby('__regime__')[indicators].mean()
    denom = (regime_summary.max() - regime_summary.min()).replace(0, 1e-10)
    return (regime_summary - regime_summary.min()) / denom


def plot_minmax_heatmap_grid(run_ids_by_model, db_path=None, results_dir=None,
                             ncols=None, figsize_per=3.5,
                             indicators=('RPI', 'UNRATE', 'FEDFUNDS', 'CPIAUCSL', 'S&P 500')):
    """Side-by-side min-max heatmaps, one per model, in a single figure.

    Same data and normalization as `plot_minmax_heatmap` for each model;
    only the layout differs. FRED-MD is loaded once and reused.
    """
    if results_dir is None:
        results_dir = RESULTS_DIR

    print("Loading FRED-MD once for all models...")
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'data', 'fred_md', 'current.csv')
    )
    df_full, _ = load_and_transform(filepath=data_path)
    available = [c for c in indicators if c in df_full.columns]
    if not available:
        print("plot_minmax_heatmap_grid: none of the requested indicators are in FRED-MD.")
        return

    items = []
    for model_name, run_id in run_ids_by_model.items():
        try:
            _, labels, _, dates = load_run_data(run_id, results_dir)
        except FileNotFoundError:
            print(f"  skipping {model_name} (run {run_id}): no embedding cached")
            continue
        common = df_full.index.intersection(dates)
        if common.empty:
            print(f"  skipping {model_name} (run {run_id}): no overlapping dates")
            continue
        df_aligned = df_full.loc[common]
        labels_aligned = pd.Series(labels, index=dates).loc[common].values
        norm = _compute_regime_minmax(df_aligned, labels_aligned, available)
        if norm.empty:
            continue
        items.append((model_name, run_id, norm))

    if not items:
        print("plot_minmax_heatmap_grid: no models with usable data.")
        return

    n = len(items)
    if ncols is None:
        ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    print(f"plot_minmax_heatmap_grid: {n} model(s) on a {nrows}x{ncols} grid.")

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(figsize_per * ncols, figsize_per * nrows),
                             squeeze=False)
    axes_flat = axes.ravel()
    label_fs = max(7, 11 - max(0, ncols - 3))

    for ax, (model_name, run_id, norm) in zip(axes_flat, items):
        # norm: rows=regimes, cols=indicators -> transpose so rows=indicators
        sns.heatmap(
            norm.T, annot=False, cmap='YlGnBu', linewidths=.4,
            cbar=False, ax=ax, vmin=0.0, vmax=1.0,
        )
        values = norm.T.to_numpy(dtype=float)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                v = values[i, j]
                color = 'white' if v >= 0.6 else '#222222'
                ax.text(j + 0.5, i + 0.5, f'{v:.2f}', ha='center', va='center',
                        color=color, fontsize=label_fs - 2)
        ax.set_title(f'{model_name} (r{run_id})', fontsize=label_fs + 1)
        ax.set_xlabel('Regime', fontsize=label_fs)
        ax.set_ylabel('')
        ax.tick_params(axis='y', labelrotation=0, labelsize=label_fs - 1)
        ax.tick_params(axis='x', labelsize=label_fs - 1)

    for ax in axes_flat[len(items):]:
        ax.set_visible(False)

    fig.suptitle('Min-max normalized regime statistics across models',
                 fontsize=14, y=0.995)
    # Single shared colorbar at right
    sm = plt.cm.ScalarMappable(cmap='YlGnBu',
                                norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    fig.tight_layout(rect=[0, 0, 0.94, 0.97])
    cbar_ax = fig.add_axes([0.955, 0.15, 0.012, 0.7])
    fig.colorbar(sm, cax=cbar_ax, label='Normalized Value')
    plt.show()


def plot_contrast_alignment_scatter(run_id, db_path=None, results_dir=None):
    """
    Plot contrast-alignment scatter plots: 
    x-axis = NBER contrast magnitude |Δ^{NBER}_i| per feature, 
    y-axis = model contrast magnitude |Δ^{model}_i|. 
    One plot per model. Points near the diagonal indicate the model 
    agrees with NBER on which features define a regime.
    """
    from scipy.stats import spearmanr
    print(f"Plotting contrast alignment scatter for run {run_id}...")
    try:
        Z, labels, probs, dates = load_run_data(run_id, results_dir)
    except FileNotFoundError:
        print(f"Data for run {run_id} not found.")
        return
        
    conn = get_db_connection(db_path)
    model_name_row = conn.execute(
        "SELECT m.model_name FROM runs r JOIN model_configs m ON r.model_config_id = m.model_config_id WHERE r.run_id = ?",
        (run_id,)
    ).fetchone()
    model_name = model_name_row[0] if model_name_row else 'Unknown Model'
    conn.close()

    # Load transformed data directly
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'data', 'fred_md', 'current.csv')
    )
    df, _ = load_and_transform(filepath=data_path)
    
    # Load NBER recessions
    nber_df = load_nber_recessions(df)
    
    # Align dates
    common_dates = df.index.intersection(dates).intersection(nber_df.index)
    if common_dates.empty:
        print("No overlapping dates for contrast alignment.")
        return
    
    df_aligned = df.loc[common_dates]
    labels_aligned = pd.Series(labels, index=dates).loc[common_dates].values
    nber_aligned = nber_df.loc[common_dates].values            # <--- Removed `.iloc[:, 0]`
    
    if nber_aligned.sum() == 0 or (nber_aligned == 0).sum() == 0:
        print("Not enough NBER recession vs expansion months for contrast.")
        return
        
    X = df_aligned.values
    feature_names = df_aligned.columns.tolist()
    
    # NBER contrast magnitude
    nber_contrast = np.abs(X[nber_aligned == 1].mean(axis=0) - X[nber_aligned == 0].mean(axis=0))
    
    # Model contrast magnitude
    base_rate = nber_aligned.mean()
    recession_mask = np.zeros(len(labels_aligned), dtype=bool)
    for label_k in np.unique(labels_aligned):
        mask = labels_aligned == label_k
        if mask.sum() == 0:
            continue
        if nber_aligned[mask].mean() > base_rate:
            recession_mask |= mask
            
    if recession_mask.sum() == 0 or (~recession_mask).sum() == 0:
        print("Model did not identify explicit recession/expansion regimes. Cannot plot contrast.")
        return
        
    model_contrast = np.abs(X[recession_mask].mean(axis=0) - X[~recession_mask].mean(axis=0))
    
    # Calculate Spearman rho
    rho, _ = spearmanr(model_contrast, nber_contrast)
    
    plt.figure(figsize=(8, 8))
    plt.scatter(nber_contrast, model_contrast, alpha=0.7, c='#1f77b4', s=60, edgecolors='white', linewidth=1)
    
    max_val = max(np.max(nber_contrast), np.max(model_contrast)) * 1.05
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, label='Diagonal (Perfect Agreement)')
    
    # Annotate top 8 most extreme features
    distances = np.sqrt(nber_contrast**2 + model_contrast**2)
    top_indices = np.argsort(distances)[-8:]
    
    for idx in top_indices:
        plt.annotate(feature_names[idx], 
                     (nber_contrast[idx], model_contrast[idx]),
                     xytext=(5, 5), textcoords='offset points',
                     fontsize=9, alpha=0.8)
                     
    plt.title(f"{model_name} - Contrast Alignment Scatter\n$\\rho$ = {rho:.3f}", fontsize=14, pad=15)
    plt.xlabel(r"NBER Contrast Magnitude $|\Delta^{NBER}_i|$", fontsize=12)
    plt.ylabel(r"Model Contrast Magnitude $|\Delta^{model}_i|$", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_model_contrast_alignment_summary(db_path=None, k=None, k_per_model=None, top_n=20):
    """
    One point per model:
      x = mean(|Δ_i^NBER|) over top_n features (ranked by |Δ_i^NBER|)
      y = mean(|Δ_i^model|) over the same features
    """
    from scipy.stats import spearmanr

    if db_path is None:
        db_path = DB_PATH

    # Resolve exemplar run per model (same behavior as compare)
    if k_per_model is not None:
        exemplars = select_exemplars(db_path=db_path, k=k_per_model)
    elif k is not None:
        exemplars = select_exemplars(db_path=db_path, k=k)
    else:
        exemplars = select_exemplars(db_path=db_path)

    if not exemplars:
        print("No exemplar runs found for the requested k filter.")
        return

    # Load transformed data + NBER once
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'data', 'fred_md', 'current.csv')
    )
    df, _ = load_and_transform(filepath=data_path)
    nber = load_nber_recessions(df)

    rows = []
    conn = get_db_connection(db_path)

    for model_name, info in exemplars.items():
        run_id = info["run_id"]
        try:
            _, labels, _, dates = load_run_data(run_id)
        except FileNotFoundError:
            print(f"[skip] {model_name}: missing embedding for run {run_id}")
            continue

        common_dates = df.index.intersection(dates).intersection(nber.index)
        if common_dates.empty:
            print(f"[skip] {model_name}: no overlapping dates")
            continue

        X = df.loc[common_dates].values
        labels_aligned = pd.Series(labels, index=dates).loc[common_dates].values
        nber_aligned = nber.loc[common_dates].values

        if nber_aligned.sum() == 0 or (nber_aligned == 0).sum() == 0:
            print(f"[skip] {model_name}: NBER has only one class in aligned sample")
            continue

        nber_contrast = np.abs(
            X[nber_aligned == 1].mean(axis=0) - X[nber_aligned == 0].mean(axis=0)
        )

        # Same recession-like regime rule already used in your code
        base_rate = nber_aligned.mean()
        recession_mask = np.zeros(len(labels_aligned), dtype=bool)
        for lab in np.unique(labels_aligned):
            m = labels_aligned == lab
            if m.sum() == 0:
                continue
            if nber_aligned[m].mean() > base_rate:
                recession_mask |= m

        if recession_mask.sum() == 0 or (~recession_mask).sum() == 0:
            print(f"[skip] {model_name}: no recession-like regime detected")
            continue

        model_contrast = np.abs(
            X[recession_mask].mean(axis=0) - X[~recession_mask].mean(axis=0)
        )

        n = min(top_n, len(nber_contrast))
        top_idx = np.argsort(nber_contrast)[-n:]

        x_mean = float(np.mean(nber_contrast[top_idx]))
        y_mean = float(np.mean(model_contrast[top_idx]))
        rho_top, _ = spearmanr(model_contrast[top_idx], nber_contrast[top_idx])

        rows.append({
            "model": model_name,
            "run_id": run_id,
            "x_nber_mean_topn": x_mean,
            "y_model_mean_topn": y_mean,
            "rho_topn": float(rho_top) if rho_top is not None else np.nan
        })

    conn.close()

    if not rows:
        print("No models produced valid contrast summary points.")
        return

    out = pd.DataFrame(rows).sort_values("model")

    plt.figure(figsize=(10, 8))
    sc = plt.scatter(
        out["x_nber_mean_topn"],
        out["y_model_mean_topn"],
        c=out["rho_topn"],
        cmap="viridis",
        s=140,
        edgecolors="white",
        linewidth=1.0
    )

    mx = float(max(out["x_nber_mean_topn"].max(), out["y_model_mean_topn"].max()) * 1.05)
    plt.plot([0, mx], [0, mx], "k--", alpha=0.35, label="Diagonal (perfect match)")

    for _, r in out.iterrows():
        plt.annotate(
            r["model"],
            (r["x_nber_mean_topn"], r["y_model_mean_topn"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9
        )

    plt.title(f"Model vs NBER Contrast Alignment (Top {top_n} features)")
    plt.xlabel(r"Mean NBER contrast magnitude over top features: $mean(|\Delta_i^{NBER}|)$")
    plt.ylabel(r"Mean model contrast magnitude over same features: $mean(|\Delta_i^{model}|)$")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper left")
    cb = plt.colorbar(sc)
    cb.set_label(f"Spearman $\\rho$ on top {top_n} features")
    plt.tight_layout()
    plt.show()

    print("\nContrast summary table:")
    print(out.to_string(index=False))


def plot_model_comparison(db_path=None, k=None, k_per_model=None):
    """Plot a grid comparing all key metrics across models."""
    print("Plotting model comparison across metrics...")
    
    if db_path is None:
        db_path = DB_PATH
        
    try:
        from aggregate_eval import build_summary
        df = build_summary(db_path=db_path, all_runs=True, include_extras=False, aggregate=False)
    except ImportError:
        print("Could not import aggregate_eval. Make sure you are running from the project root.")
        return
        
    if df.empty:
        print("No evaluation data found in the database. Ensure runs have been evaluated.")
        return

    # Resolve run_ids to compare
    if k_per_model is not None:
        exemplars = select_exemplars(db_path=db_path, k=k_per_model)
    elif k is not None:
        exemplars = select_exemplars(db_path=db_path, k=k)
    else:
        exemplars = select_exemplars(db_path=db_path)

    if not exemplars:
        print("No exemplar runs found for the requested k filter.")
        return

    run_ids = {info['run_id'] for info in exemplars.values()}
    df = df[df['run_id'].isin(run_ids)].copy()

    if df.empty:
        print("No summary rows matched exemplar run_ids.")
        return
        
    # Filter out models where all metrics are N/A or '-'
    df = df.replace(['N/A', '—', 'None', ''], np.nan)
    
    # We will plot 6 key metrics: 'ARI vs NBER', 'T(k)', 'Silhouette', 'QPS', 'Concordance', 'TP F1'
    metrics_to_plot = [
        ('ARI vs NBER', 'Clustering Validity: NBER Concordance (ARI)', 'Adjusted Rand Index (Higher is better)', True),
        ('T(k)', 'Manifold Quality: Trustworthiness', 'Trustworthiness (Higher is better)', True),
        ('Silhouette', 'Internal Cluster Validity: Silhouette Score', 'Silhouette Coefficient (Higher is better)', True),
        ('QPS', 'Econometric Error vs NBER: QPS Score', 'Quadratic Probability Score (Lower is better)', False),
        ('Concordance', 'Econometric Concordance vs NBER', 'Concordance Index (Higher is better)', True),
        ('TP F1', 'Turning Point F1 (w=3)', 'F1 Score (Higher is better)', True)
    ]
    
    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    axes = axes.flatten()
    
    for i, (metric, title, xlabel, ascending_is_better) in enumerate(metrics_to_plot):
        if metric not in df.columns:
            axes[i].set_visible(False)
            continue
            
        plot_df = df.dropna(subset=[metric]).copy()
        if plot_df.empty:
            axes[i].set_visible(False)
            continue
            
        plot_df[metric] = pd.to_numeric(plot_df[metric])
        plot_df = plot_df.sort_values(metric, ascending=not ascending_is_better)
        
        sns.barplot(x=metric, y='Model', data=plot_df, ax=axes[i], palette='viridis')
        axes[i].set_title(title)
        axes[i].set_xlabel(xlabel)
        axes[i].set_ylabel('')
        
        # Add labels to bars
        for container in axes[i].containers:
            axes[i].bar_label(container, fmt='%.3f', padding=3)
    plt.tight_layout()
    plt.show()


def _load_curve_from_extra(extra_json, kind):
    """Pull the per-k curve out of a results_evaluation.metric_extra JSON blob.

    The curve is stored as {str(k): value, ...} under the `curve` key;
    a missing or malformed blob returns None so the caller can skip the run.
    """
    if not extra_json:
        return None
    try:
        payload = json.loads(extra_json)
    except (ValueError, TypeError):
        return None
    curve = payload.get('curve') if isinstance(payload, dict) else None
    if not curve:
        return None
    try:
        return {int(k): float(v) for k, v in curve.items()
                if v is not None and not (isinstance(v, float) and np.isnan(v))}
    except (TypeError, ValueError):
        return None


def plot_trustworthiness_curves(db_path=None, metric_name='trustworthiness',
                                include_continuity=True):
    """Plot T(k) (and optionally C(k)) vs k ∈ {5..50} for every model in the DB.

    Reads the per-k curves stashed in `results_evaluation.metric_extra` by
    manifold_metrics.compute_all, so no re-computation is needed. Each model's
    latest run contributes one curve; if multi-seed runs exist, they're
    averaged at each k (with a shaded ±1σ band).
    """
    print(f"Plotting {metric_name} curves across models...")
    conn = get_db_connection(db_path)
    query = """
        SELECT mc.model_name, re.run_id, re.metric_extra
        FROM results_evaluation re
        JOIN runs r ON r.run_id = re.run_id
        JOIN model_configs mc ON mc.model_config_id = r.model_config_id
        WHERE re.metric_layer = 'manifold' AND re.metric_name = ?
        ORDER BY mc.model_name, re.run_id
    """
    rows = conn.execute(query, (metric_name,)).fetchall()
    conn.close()

    # Group curves by model across seeds
    curves_by_model = {}
    for model_name, _run_id, extra_json in rows:
        curve = _load_curve_from_extra(extra_json, metric_name)
        if curve is None:
            continue
        curves_by_model.setdefault(model_name, []).append(curve)

    if not curves_by_model:
        print(f"No {metric_name} curves found in results_evaluation.")
        return

    # Determine the shared k-axis (union of all ks seen)
    all_ks = sorted({k for curves in curves_by_model.values()
                     for c in curves for k in c.keys()})

    fig, axes = plt.subplots(1, 2 if include_continuity else 1,
                             figsize=(14 if include_continuity else 8, 5),
                             squeeze=False)
    ax = axes[0, 0]

    colors = plt.cm.tab10(np.linspace(0, 1, len(curves_by_model)))
    for color, (model_name, curves) in zip(colors, curves_by_model.items()):
        matrix = np.full((len(curves), len(all_ks)), np.nan)
        for i, curve in enumerate(curves):
            for j, k in enumerate(all_ks):
                if k in curve:
                    matrix[i, j] = curve[k]
        mean = np.nanmean(matrix, axis=0)
        std = np.nanstd(matrix, axis=0)
        ax.plot(all_ks, mean, '-o', label=f'{model_name} (N={len(curves)})',
                color=color, linewidth=2, markersize=5)
        if len(curves) > 1:
            ax.fill_between(all_ks, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_xlabel('k (neighborhood size)')
    ax.set_ylabel(metric_name.replace('_', ' ').title())
    ax.set_title(f'{metric_name.replace("_", " ").title()} across neighborhood sizes')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)

    if include_continuity:
        ax2 = axes[0, 1]
        conn = get_db_connection(db_path)
        rows_c = conn.execute(query.replace(
            "metric_name = ?", "metric_name = 'continuity'"), ()).fetchall()
        conn.close()
        cont_by_model = {}
        for model_name, _run_id, extra_json in rows_c:
            curve = _load_curve_from_extra(extra_json, 'continuity')
            if curve is None:
                continue
            cont_by_model.setdefault(model_name, []).append(curve)

        all_ks_c = sorted({k for curves in cont_by_model.values()
                           for c in curves for k in c.keys()}) or all_ks
        for color, (model_name, curves) in zip(colors, cont_by_model.items()):
            matrix = np.full((len(curves), len(all_ks_c)), np.nan)
            for i, curve in enumerate(curves):
                for j, k in enumerate(all_ks_c):
                    if k in curve:
                        matrix[i, j] = curve[k]
            mean = np.nanmean(matrix, axis=0)
            std = np.nanstd(matrix, axis=0)
            ax2.plot(all_ks_c, mean, '-o', label=f'{model_name} (N={len(curves)})',
                     color=color, linewidth=2, markersize=5)
            if len(curves) > 1:
                ax2.fill_between(all_ks_c, mean - std, mean + std, alpha=0.15, color=color)
        ax2.set_xlabel('k (neighborhood size)')
        ax2.set_ylabel('Continuity C(k)')
        ax2.set_title('Continuity across neighborhood sizes')
        ax2.legend(loc='lower right', fontsize=9)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_sc_hmm_diagnostic_grid(pca_dims=(5, 10, 15, 20),
                                local_scaling_ks=(5, 7, 10, 15),
                                window_sizes=(3, 5, 7, 13, 21),
                                n_regimes=3, random_state=42):
    """Sweep SC-HMM hyperparameters and plot silhouette/eigengap diagnostic grid.

    Builds three panels:
      1. Silhouette vs (pca_dim, local_scaling_k) at fixed k=n_regimes
      2. Eigengap profile at each local_scaling_k choice (pca_dim=15)
      3. Silhouette vs rolling-window length

    This exists to answer the proposal's question: is the k=n_regimes choice
    robust, or is the spectral gap so shallow that any parameter shift flips
    the answer?
    """
    print("Computing SC-HMM diagnostic grid (this may take a minute)...")

    # Lazy imports: SC-HMM only needed here, not at module load time.
    from preprocessor import preprocess_data
    from models.spectral_hmm import fit_spectral_hmm

    transformed, _ = load_and_transform()
    X_pre = preprocess_data(transformed, use_pca=False, winsor_sigma=5.0)

    # --- Grid 1: silhouette over (pca_dim × local_scaling_k) at fixed windows
    fixed_windows = (5, 13)
    sil_grid = np.full((len(pca_dims), len(local_scaling_ks)), np.nan)
    eigengap_by_lsk = {}
    for i, pca_dim in enumerate(pca_dims):
        for j, lsk in enumerate(local_scaling_ks):
            try:
                best, _ = fit_spectral_hmm(
                    X_pre, window_sizes=fixed_windows,
                    pca_components=pca_dim, local_scaling_k=lsk,
                    k_range=[n_regimes], random_state=random_state)
                sil_grid[i, j] = best['silhouette']
                if pca_dim == 15:
                    eigengap_by_lsk[lsk] = np.diff(best['eigenvalues'][:21])
            except Exception as exc:
                print(f"  ({pca_dim}, {lsk}) failed: {exc!r}")

    # --- Grid 2: silhouette vs rolling-window length (single window each)
    window_sil = {}
    for w in window_sizes:
        try:
            best, _ = fit_spectral_hmm(
                X_pre, window_sizes=(w,),
                pca_components=15, local_scaling_k=7,
                k_range=[n_regimes], random_state=random_state)
            window_sil[w] = best['silhouette']
        except Exception as exc:
            print(f"  window={w} failed: {exc!r}")

    # --- Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: silhouette heatmap
    ax = axes[0]
    im = ax.imshow(sil_grid, aspect='auto', cmap='viridis', origin='lower')
    ax.set_xticks(range(len(local_scaling_ks)))
    ax.set_xticklabels(local_scaling_ks)
    ax.set_yticks(range(len(pca_dims)))
    ax.set_yticklabels(pca_dims)
    ax.set_xlabel('local_scaling_k')
    ax.set_ylabel('pca_components')
    ax.set_title(f'Silhouette (k={n_regimes}) vs PCA dim × local scaling')
    for i in range(len(pca_dims)):
        for j in range(len(local_scaling_ks)):
            v = sil_grid[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                        color='white' if v < np.nanmedian(sil_grid) else 'black')
    plt.colorbar(im, ax=ax, label='Silhouette')

    # Panel 2: eigengap profile by local_scaling_k
    ax = axes[1]
    for lsk, gaps in eigengap_by_lsk.items():
        ax.plot(np.arange(1, len(gaps) + 1), gaps, '-o',
                label=f'local_scaling_k={lsk}', linewidth=2, markersize=4)
    ax.set_xlabel('Eigenvalue index')
    ax.set_ylabel('Eigengap λ_{i+1} − λ_i')
    ax.set_title('Eigengap profile (pca_dim=15)')
    ax.axvline(n_regimes - 1, color='red', linestyle='--', alpha=0.5,
               label=f'k={n_regimes} boundary')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: silhouette vs rolling window
    ax = axes[2]
    if window_sil:
        ws = sorted(window_sil)
        ax.plot(ws, [window_sil[w] for w in ws], '-o',
                linewidth=2, markersize=6, color='tab:orange')
        ax.set_xlabel('Rolling window length (months)')
        ax.set_ylabel('Silhouette')
        ax.set_title(f'Silhouette vs rolling window (k={n_regimes})')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def _fetch_radar_for_run(run_id, db_path=None):
    """Return (model_name, radar_dict) or (model_name, None) if missing."""
    conn = get_db_connection(db_path)
    name_row = conn.execute(
        "SELECT m.model_name FROM runs r JOIN model_configs m "
        "ON r.model_config_id = m.model_config_id WHERE r.run_id = ?",
        (run_id,),
    ).fetchone()
    radar_row = conn.execute(
        "SELECT metric_extra FROM results_evaluation "
        "WHERE run_id = ? AND metric_layer = 'characterization' "
        "AND metric_name = 'radar_data'",
        (run_id,),
    ).fetchone()
    conn.close()

    model_name = name_row[0] if name_row else 'Unknown'
    if not radar_row or not radar_row[0]:
        return model_name, None
    radar = json.loads(radar_row[0])
    return model_name, (radar if radar else None)


def _draw_radar_on_ax(ax, radar, title, label_fontsize=10, legend_fontsize=9,
                      legend_anchor=(1.25, 1.0), legend_prefix='Regime '):
    """Render one radar polygon-per-regime onto a polar Axes.

    Returns False if `radar` is missing the canonical indicators (caller
    should skip / hide the subplot in that case).
    """
    from characterization import RADAR_INDICATORS

    regimes = sorted(int(k) for k in radar.keys())
    indicators = [c for c in RADAR_INDICATORS if c in radar[str(regimes[0])]]
    if not indicators:
        return False

    angles = np.linspace(0, 2 * np.pi, len(indicators), endpoint=False).tolist()
    angles += angles[:1]
    colors = plt.cm.tab10(np.linspace(0, 1, len(regimes)))

    all_vals = []
    for color, regime in zip(colors, regimes):
        vals = [radar[str(regime)][ind]['mean'] for ind in indicators]
        all_vals.extend(vals)
        vals_closed = vals + vals[:1]
        ax.plot(angles, vals_closed, color=color, linewidth=1.8,
                label=f'{legend_prefix}{regime}')
        ax.fill(angles, vals_closed, color=color, alpha=0.15)

    lim = max(abs(min(all_vals)), abs(max(all_vals))) * 1.1 or 1.0
    ax.set_ylim(-lim, lim)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(indicators, fontsize=label_fontsize)
    ax.tick_params(axis='y', labelsize=max(6, label_fontsize - 3))
    ax.grid(True, alpha=0.4)
    ax.set_title(title, pad=14, fontsize=label_fontsize + 1)
    ax.legend(loc='upper right', bbox_to_anchor=legend_anchor,
              fontsize=legend_fontsize)
    return True


def plot_radar(run_id, db_path=None, results_dir=None):
    """Polar radar chart of per-regime means for the canonical FRED-MD indicators.

    Reads the cached `radar_data` blob written by characterization.compute_all
    (one entry per regime, each with mean/std for every indicator in
    RADAR_INDICATORS). Renders one polygon per regime in z-scored space.
    """
    print(f"Plotting radar chart for run {run_id}...")
    model_name, radar = _fetch_radar_for_run(run_id, db_path=db_path)
    if radar is None:
        print(f"  no radar_data for run {run_id}; "
              f"run `python -m src.run_evaluation --run-id {run_id}` first.")
        return

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
    ok = _draw_radar_on_ax(ax, radar,
                           title=f'{model_name} — Run {run_id}',
                           label_fontsize=10, legend_fontsize=9)
    if not ok:
        print(f"  no canonical indicators present in radar_data for run {run_id}.")
        plt.close(fig)
        return

    plt.tight_layout()
    plt.show()


def plot_radar_grid(run_ids_by_model, db_path=None, ncols=None, figsize_per=3.5):
    """One radar chart per model, laid out in a single NxM polar-subplot figure.

    Skips models whose radar_data isn't in the DB. The grid auto-sizes to
    a near-square shape unless `ncols` is given.
    """
    items = []
    for model_name, run_id in run_ids_by_model.items():
        name, radar = _fetch_radar_for_run(run_id, db_path=db_path)
        if radar is None:
            print(f"  skipping {model_name} (run {run_id}): no radar_data")
            continue
        # Use model_name from caller (matches exemplars dict ordering).
        items.append((model_name, run_id, radar))

    if not items:
        print("plot_radar_grid: no models with radar data.")
        return

    n = len(items)
    if ncols is None:
        ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    print(f"plot_radar_grid: {n} model(s) on a {nrows}x{ncols} grid.")

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per * ncols, figsize_per * nrows),
        subplot_kw={'projection': 'polar'},
        squeeze=False,
    )
    axes_flat = axes.ravel()

    # Smaller labels/legend on a grid so they don't collide.
    label_fs = max(7, 11 - max(0, ncols - 3))
    legend_fs = max(6, 9 - max(0, ncols - 3))

    for ax, (model_name, run_id, radar) in zip(axes_flat, items):
        ok = _draw_radar_on_ax(
            ax, radar,
            title=f'{model_name} (r{run_id})',
            label_fontsize=label_fs,
            legend_fontsize=legend_fs,
            legend_anchor=(1.35, 1.1),
            legend_prefix='R',
        )
        if not ok:
            ax.set_visible(False)

    # Hide leftover empty cells in the trailing row.
    for ax in axes_flat[len(items):]:
        ax.set_visible(False)

    fig.suptitle('Per-regime canonical indicators (radar) across models',
                 fontsize=14, y=0.995)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize Regime Clustering Experiments")
    parser.add_argument('--run-id', type=int, help="Plot embedding and timeline for a specific run ID")
    parser.add_argument('--exemplar', type=str, help="Plot the exemplar run for a specific model")
    parser.add_argument('--all-exemplars', action='store_true', help="Plot the exemplar run for every model")
    parser.add_argument('--compare', action='store_true', help="Plot evaluation metrics comparison across all models")
    parser.add_argument('--trustworthiness-curves', action='store_true',
                        help="Plot T(k) and C(k) curves across models.")
    parser.add_argument('--sc-hmm-grid', action='store_true',
                        help="Sweep SC-HMM hyperparameters and plot diagnostic grid.")
    parser.add_argument('--sc-hmm-k', type=int, default=3,
                        help="Number of regimes to fix when running the SC-HMM grid.")

    parser.add_argument('--k', type=int, default=None,
                    help="Restrict comparison to exemplar runs at this K.")
    parser.add_argument('--k-per-model', type=str, default=None,
                    help='Per-model K override, e.g. "PCA+GMM=3,GaussianHMM=5"')
    parser.add_argument('--contrast-summary', action='store_true',
                        help='One-point-per-model contrast alignment summary plot.')
    parser.add_argument('--radar', action='store_true',
                        help='Plot ONLY the per-regime radar chart (skip the rest '
                             'of the bundle). Combine with --run-id, --exemplar, '
                             'or --all-exemplars; alone, falls back to all exemplars.')
    parser.add_argument('--radar-grid', action='store_true',
                        help='Plot per-regime radars for all exemplars on a single '
                             'figure in an NxM grid. Use --radar-cols N to set columns.')
    parser.add_argument('--radar-cols', type=int, default=None,
                        help='With --radar-grid: number of columns (default: square layout).')
    parser.add_argument('--minmax-grid', action='store_true',
                        help='Side-by-side min-max regime-stats heatmaps for every '
                             'exemplar on a single figure.')
    parser.add_argument('--minmax-cols', type=int, default=None,
                        help='With --minmax-grid: number of columns (default: square layout).')
    parser.add_argument('--top-n', type=int, default=20,
                        help='Top N features by |Δ^NBER| used in contrast summary (default: 20).')

    args = parser.parse_args()

    if args.k is not None and args.k_per_model is not None:
        parser.error("Use either --k or --k-per-model, not both.")

    kpm = None
    if args.k_per_model:
        try:
            kpm = _parse_k_per_model(args.k_per_model)
        except ValueError as exc:
            parser.error(str(exc))

    if args.compare:
        plot_model_comparison(k=args.k, k_per_model=kpm)

    if args.trustworthiness_curves:
        plot_trustworthiness_curves()

    if args.sc_hmm_grid:
        plot_sc_hmm_diagnostic_grid(n_regimes=args.sc_hmm_k)

    def plot_all_for_run(run_id):
        try:
            plot_embedding(run_id)
            plot_regime_timeline(run_id)
            plot_regime_frequencies(run_id)
            plot_time_series_clustering(run_id)
            plot_minmax_heatmap(run_id)
            plot_contrast_alignment_scatter(run_id)
        except Exception as e:
            print(f"Failed to plot run {run_id}: {e}")

    if args.minmax_grid:
        exemplars = select_exemplars()
        run_ids = {m: info['run_id'] for m, info in exemplars.items()}
        plot_minmax_heatmap_grid(run_ids, ncols=args.minmax_cols)

    if args.radar_grid:
        exemplars = select_exemplars()
        run_ids = {m: info['run_id'] for m, info in exemplars.items()}
        plot_radar_grid(run_ids, ncols=args.radar_cols)
    elif args.radar:
        # Radar-only path: skip the full bundle entirely.
        if args.run_id is not None:
            plot_radar(args.run_id)
        elif args.exemplar:
            exemplars = select_exemplars()
            if args.exemplar not in exemplars:
                print(f"No exemplar found for model: {args.exemplar}")
            else:
                plot_radar(exemplars[args.exemplar]['run_id'])
        else:
            # Default: every exemplar (covers --all-exemplars and the bare flag)
            exemplars = select_exemplars()
            for idx, (m_name, info) in enumerate(exemplars.items(), 1):
                print(f"\n--- {idx}/{len(exemplars)}: {m_name} (run {info['run_id']}) ---")
                try:
                    plot_radar(info['run_id'])
                except Exception as exc:
                    print(f"  failed: {exc!r}")
    else:
        if args.run_id is not None:
            plot_all_for_run(args.run_id)

        if args.exemplar:
            exemplars = select_exemplars()
            if args.exemplar not in exemplars:
                print(f"No exemplar found for model: {args.exemplar}")
            else:
                print(f"Plotting exemplar for {args.exemplar} (run {exemplars[args.exemplar]['run_id']})")
                plot_all_for_run(exemplars[args.exemplar]['run_id'])

        if args.all_exemplars:
            exemplars = select_exemplars()
            for idx, (m_name, info) in enumerate(exemplars.items(), 1):
                print(f"\n--- {idx}/{len(exemplars)}: Plotting exemplar for {m_name} (run {info['run_id']}) ---")
                plot_all_for_run(info['run_id'])

    if args.contrast_summary:
        plot_model_contrast_alignment_summary(k=args.k, k_per_model=kpm, top_n=args.top_n)

    if not any([args.compare, args.trustworthiness_curves,
                args.sc_hmm_grid, args.run_id is not None,
                args.exemplar, args.all_exemplars, args.radar,
                args.radar_grid, args.minmax_grid, args.contrast_summary]):
        parser.print_help()
