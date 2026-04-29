#!/usr/bin/env python
"""
Diagnostic scripts to address the review comments:
1. OECD vs NBER Lag Analysis (Checks if OECD CLI leads/lags NBER recessions)
2. Manifold vs Detection Tradeoff (Scatter plot of T(k=15) vs Binary ARI)
"""
import os
import sys
import sqlite3
import numpy as pd
import pandas as pd
import matplotlib
import numpy as np

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_loader import load_and_transform, load_nber_recessions
from evaluation.econometric import harding_pagan_concordance

# ---- 1. OECD Lead/Lag Check ----

def _load_oecd_cli_regime(index):
    # Quick duplicate of the dataloader logic to avoid circular imports if it fails
    oecd_path = os.path.join(project_root, 'data', 'oecd_cli.csv')
    if not os.path.exists(oecd_path):
        return None
    df = pd.read_csv(oecd_path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df.set_index('DATE', inplace=True)
    
    # Binarize based on CLI < 100 (below long-term trend)
    regime = (df['oecd_cli'] < 100).astype(int)
    
    # Reindex to match the Fred-MD dates, ffill missing
    regime_aligned = regime.reindex(index, method='ffill').fillna(0)
    return regime_aligned

def plot_oecd_lag_analysis():
    print("Testing OECD vs NBER Lead/Lag alignment...")
    
    transformed, _ = load_and_transform()
    nber = load_nber_recessions(transformed).values
    
    oecd = _load_oecd_cli_regime(transformed.index)
    if oecd is None:
        print("OECD file not found.")
        return
        
    oecd = oecd.values
    
    shifts = range(-18, 19) # Check lead/lag from -18 months to +18 months
    concordances = []
    
    for shift in shifts:
        # Shift OECD series
        if shift < 0:
            shifted_oecd = oecd[-shift:]
            trimmed_nber = nber[:shift]
        elif shift > 0:
            shifted_oecd = oecd[:-shift]
            trimmed_nber = nber[shift:]
        else:
            shifted_oecd = oecd
            trimmed_nber = nber
            
        score = harding_pagan_concordance(shifted_oecd, trimmed_nber)
        concordances.append(score)
        
    plt.figure(figsize=(10, 5))
    plt.plot(shifts, concordances, marker='o', linewidth=2, color='darkorange')
    plt.axvline(0, color='black', linestyle='--', alpha=0.5, label='Coincident (No Shift)')
    
    best_shift = shifts[np.argmax(concordances)]
    best_score = np.max(concordances)
    plt.axvline(best_shift, color='red', linestyle='-.', alpha=0.8, 
                label=f'Max Concordance ({best_score:.3f}) at Shift {best_shift}mo')
    
    plt.title("OECD CLI vs NBER Concordance across Time Shifts\nNegative Shift = OECD leads NBER")
    plt.xlabel("Shift in months applied to NBER (Negative = OECD happens *before* NBER)")
    plt.ylabel("Harding-Pagan Concordance")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---- 2. Representation vs Detection Tradeoff Scatter Plot ----

def plot_manifold_vs_detection():
    print("Generating Manifold Quality vs Detection scatter plot...")
    db_path = os.path.join(project_root, 'results', 'runs.db')
    if not os.path.exists(db_path):
        print("No DB found.")
        return
        
    conn = sqlite3.connect(db_path)
    
    # Query Latest Runs
    query = """
    WITH LatestRuns AS (
        SELECT MAX(r.run_id) as run_id, mc.model_name
        FROM runs r
        JOIN model_configs mc ON r.model_config_id = mc.model_config_id
        GROUP BY mc.model_name
    )
    SELECT lr.model_name,
           MAX(CASE WHEN re.metric_name = 'trustworthiness' THEN re.metric_value END) as trustworthiness,
           MAX(CASE WHEN re.metric_name = 'ari_nber_binary' THEN re.metric_value END) as ari_binary,
           MAX(CASE WHEN re.metric_name = 'ari_nber' THEN re.metric_value END) as ari_multi
    FROM LatestRuns lr
    JOIN results_evaluation re ON lr.run_id = re.run_id
    GROUP BY lr.model_name
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Clean up names and drop nulls
    df = df.dropna(subset=['trustworthiness'])
    
    # Use ARI binary if available, else fallback to multi
    df['detection_score'] = df['ari_binary'].fillna(df['ari_multi'])
    df = df.dropna(subset=['detection_score'])
    
    plt.figure(figsize=(9, 7))
    
    for i, row in df.iterrows():
        x = row['trustworthiness']
        y = row['detection_score']
        
        # Color coding: Supervised = Red, Unsupervised = Blue
        is_supervised = 'LDA' in row['model_name'] or 'QDA' in row['model_name']
        color = 'firebrick' if is_supervised else 'steelblue'
        marker = 's' if is_supervised else 'o'
        
        plt.scatter(x, y, color=color, s=120, marker=marker, edgecolors='white', linewidth=1.5, zorder=5)
        
        # Offset text slightly
        plt.text(x + 0.015, y, row['model_name'], fontsize=10, 
                 va='center', ha='left', weight='bold' if is_supervised else 'normal')

    # Draw quadrants to help the narrative
    plt.axhline(0.5, color='gray', linestyle='--', alpha=0.3, zorder=1)
    plt.axvline(0.8, color='gray', linestyle='--', alpha=0.3, zorder=1)

    plt.title("The Representation-vs-Detection Paradox\nModels with perfectly preserved manifolds fail to detect recessions", fontsize=14, weight='bold')
    plt.xlabel("Manifold Quality: Trustworthiness T(k=15) -> Higher preserves original topology", fontsize=12)
    plt.ylabel("Regime Detection: Binary ARI vs NBER -> Higher matches recessions better", fontsize=12)
    plt.xlim(min(0.5, df['trustworthiness'].min() - 0.1), 1.05)
    plt.ylim(min(-0.15, df['detection_score'].min() - 0.1), 1.05)
    
    # Add custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Unsupervised (Discovery)', markerfacecolor='steelblue', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Supervised (Ceiling)', markerfacecolor='firebrick', markersize=10)
    ]
    plt.legend(handles=legend_elements, loc='upper left')
    
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    print("Generating review diagnostic plots...")
    plot_oecd_lag_analysis()
    plot_manifold_vs_detection()
