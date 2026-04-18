"""Run every config under configs/ end-to-end (train + evaluate).

Usage
-----
    python -m src.run_all
    python -m src.run_all --skip-eval
    python -m src.run_all --only baseline.yaml,hmm.yaml
"""
import os
import sys
import argparse
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_loader import load_config
from run_experiment import run_experiment
from run_evaluation import evaluate_run


CONFIGS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs'))


def _gather_configs(only=None):
    """Return the list of configs to run. Skips disabled configs (e.g., UMAP
    bonus with `enabled: false`) and anything the caller explicitly filtered.
    """
    files = sorted(f for f in os.listdir(CONFIGS_DIR) if f.endswith('.yaml'))
    if only:
        requested = {o.strip() for o in only.split(',')}
        files = [f for f in files if f in requested]

    out = []
    for f in files:
        cfg = load_config(f)
        if cfg.get('enabled') is False:
            print(f"[run_all] skipping {f} (enabled=false)")
            continue
        out.append(f)
    return out


def run_all(skip_eval=False, only=None, db_path=None, results_dir=None):
    files = _gather_configs(only=only)
    print(f"[run_all] will execute {len(files)} configs: {files}")

    outcomes = []
    for fname in files:
        path = os.path.join(CONFIGS_DIR, fname)
        print(f"\n===== {fname} =====")
        try:
            run_id = run_experiment(path, db_path=db_path, results_dir=results_dir)
            if not skip_eval:
                evaluate_run(run_id, db_path=db_path, results_dir=results_dir)
            outcomes.append((fname, run_id, None))
        except Exception as exc:
            traceback.print_exc()
            outcomes.append((fname, None, repr(exc)))

    print("\n===== SUMMARY =====")
    for fname, run_id, err in outcomes:
        status = f"run_id={run_id}" if err is None else f"FAILED: {err}"
        print(f"  {fname:30s} -> {status}")
    return outcomes


def main():
    parser = argparse.ArgumentParser(description="Run all configs end-to-end.")
    parser.add_argument('--skip-eval', action='store_true',
                        help="Train only; skip Phase 3 evaluation.")
    parser.add_argument('--only', default=None,
                        help="Comma-separated config filenames to include.")
    parser.add_argument('--db', default=None)
    parser.add_argument('--results-dir', default=None)
    args = parser.parse_args()
    run_all(skip_eval=args.skip_eval, only=args.only,
            db_path=args.db, results_dir=args.results_dir)


if __name__ == '__main__':
    main()
