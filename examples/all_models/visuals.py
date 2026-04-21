#!/usr/bin/env python
"""
Example visualization script.
Run from project root:
    python examples/all_models/visuals.py
"""
import os
import sys

# Tell Python where to find the 'src' folder (2 levels up from this file)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

import matplotlib
matplotlib.use('TkAgg')  # Interactive backend (works on Windows)
import matplotlib.pyplot as plt

from src.select_exemplar import select_exemplars
from src.run_visualizations import (
    plot_trustworthiness_curves,
    plot_model_comparison,
    plot_sc_hmm_diagnostic_grid,
    plot_embedding
)

def main():
    print("Starting visualizations...")
    print()

    print("1. Trustworthiness & Continuity curves...")
    try:
        plot_trustworthiness_curves(include_continuity=True)
        print("   ✓ Trustworthiness plot complete")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    
    print()
    print("2. Model comparison metrics...")
    try:
        plot_model_comparison()
        print("   ✓ Model comparison complete")
    except Exception as e:
        print(f"   ✗ Failed: {e}")

    print()
    print("3. Q_NX (Local Neighborhood Preservation)...")
    try:
        plot_trustworthiness_curves(metric_name='q_nx', include_continuity=False)
    except Exception as e:
        print(f"   ✗ Q_NX Failed: {e}")

    print("4. R_NX (Global Neighborhood Preservation)...")
    try:
        plot_trustworthiness_curves(metric_name='r_nx', include_continuity=False)
    except Exception as e:
        print(f"   ✗ R_NX Failed: {e}")

    print("5. LCMC (Local Continuity Meta-Criterion)...")
    try:
        plot_trustworthiness_curves(metric_name='lcmc', include_continuity=False)
    except Exception as e:
        print(f"   ✗ LCMC Failed: {e}")

    print()
    print("6. Plotting Latent Space Embeddings for Best Models...")
    try:
        exemplars = select_exemplars()  # gets the best run for each model
        for model_name, info in exemplars.items():
            run_id = info['run_id']
            print(f"   -> Plotting embedding for {model_name} (Run: {run_id})")
            plot_embedding(run_id)
    except Exception as e:
        print(f"   ✗ Embeddings Failed: {e}")

    print("Done. Close plot windows to exit.")

if __name__ == '__main__':
    main()