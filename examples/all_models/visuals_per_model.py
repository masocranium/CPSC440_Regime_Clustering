#!/usr/bin/env python
"""
Example visualization script to plot model-specific graphics.
Run from project root:
    python examples/all_models/visuals_per_model.py

To filter by model or k:
    python examples/all_models/visuals_per_model.py --k 2
    python examples/all_models/visuals_per_model.py --model GaussianHMM --k 4
"""
import os
import sys
import argparse

# Tell Python where to find the 'src' folder (2 levels up from this file)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(project_root, 'src'))

import matplotlib
matplotlib.use('TkAgg')  # Interactive backend (works on Windows)
import matplotlib.pyplot as plt

# Import the individual plotting functions and the exemplar selector
from run_visualizations import (
    plot_embedding,
    plot_regime_timeline,
    plot_regime_frequencies,
    plot_time_series_clustering,
    plot_minmax_heatmap,
)
from select_exemplar import select_exemplars

def main():
    parser = argparse.ArgumentParser()
    # Changed from --model to --models with nargs='+'
    parser.add_argument('--models', nargs='+', default=None, 
                        help="Plot specific models (e.g., GaussianHMM PCA+GMM)")
    parser.add_argument('--k', type=int, default=None, help="Force a specific number of regimes (k)")
    args = parser.parse_args()

    print("Starting per-model visualizations...\n")
    
    try:
        # 1. Get all available best exemplars
        all_exemplars = select_exemplars(k=args.k)
        
        # 2. Filter them locally to the ones you requested
        if args.models:
            exemplars = {m: info for m, info in all_exemplars.items() if m in args.models}
        else:
            exemplars = all_exemplars

    except Exception as e:
        print(f"Failed to load exemplars: {e}")
        return

    if not exemplars:
        print(f"No matching runs found for models: {args.models} with k={args.k}")
        return

    for model_name, info in exemplars.items():
        run_id = info['run_id']
        k = info.get('k') or "varying"
        
        print(f"==================================================")
        print(f"Plotting for {model_name} (Run ID: {run_id}, k={k})")
        print(f"==================================================")
        
        try:
            print("  -> Plotting Regime Timeline")
            plot_regime_timeline(run_id)
            
            print("  -> Plotting Latent Embedding")
            plot_embedding(run_id)
            
            print("  -> Plotting Regime Frequencies")
            plot_regime_frequencies(run_id)
            
            print("  -> Plotting State Probabilities")
            plot_time_series_clustering(run_id)
            
            print("  -> Plotting Min-Max Heatmap")
            plot_minmax_heatmap(run_id)
            
        except Exception as e:
            print(f"  ✗ Failed plotting for {model_name}: {e}")
            
        print()

    print("Done. Close all plot windows to exit.")

if __name__ == '__main__':
    main()
