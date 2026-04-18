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
from run_experiment import run_experiment, _find_first_random_state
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


def run_all(skip_eval=False, only=None, db_path=None, results_dir=None,
            n_runs=1, base_seed=None, n_runs_per_model=None):
    """Run every non-disabled config.

    Parameters
    ----------
    n_runs : int
        Default number of seeds to sweep per config. 1 = original behavior.
    base_seed : int | None
        If set, seeds are base_seed..base_seed+n_runs-1. If None, the first
        seed is whatever the config's own `random_state` is and subsequent
        seeds increment from there.
    n_runs_per_model : dict[str, int] | None
        Per-config override, e.g. {'mixture_vae.yaml': 10, 'baseline.yaml': 1}.
        Anything not in the dict falls back to `n_runs`.
    """
    files = _gather_configs(only=only)
    print(f"[run_all] will execute {len(files)} configs: {files}")

    per_model = n_runs_per_model or {}
    outcomes = []
    for fname in files:
        path = os.path.join(CONFIGS_DIR, fname)
        n = int(per_model.get(fname, n_runs))
        print(f"\n===== {fname} (n_runs={n}) =====")

        if n <= 1 and base_seed is None:
            # Preserve the original single-run code path (no seed override).
            try:
                run_id = run_experiment(path, db_path=db_path, results_dir=results_dir)
                if not skip_eval:
                    evaluate_run(run_id, db_path=db_path, results_dir=results_dir)
                outcomes.append((fname, [run_id], None))
            except Exception as exc:
                traceback.print_exc()
                outcomes.append((fname, [], repr(exc)))
            continue

        # Multi-seed sweep
        if base_seed is not None:
            start = base_seed
        else:
            cfg_probe = load_config(fname)
            start = _find_first_random_state(cfg_probe) or 42

        run_ids = []
        err = None
        for i in range(n):
            seed = start + i
            try:
                print(f"--- {fname} seed {seed} ({i + 1}/{n}) ---")
                run_id = run_experiment(path, db_path=db_path,
                                        results_dir=results_dir,
                                        seed_override=seed)
                if not skip_eval:
                    evaluate_run(run_id, db_path=db_path, results_dir=results_dir)
                run_ids.append(run_id)
            except Exception as exc:
                traceback.print_exc()
                err = repr(exc)
                break
        outcomes.append((fname, run_ids, err))

    print("\n===== SUMMARY =====")
    for fname, run_ids, err in outcomes:
        if err is not None:
            status = f"FAILED after {len(run_ids)} seeds: {err}"
        else:
            status = f"run_ids={run_ids}"
        print(f"  {fname:30s} -> {status}")
    return outcomes


def _parse_per_model(spec):
    """Parse '--n-runs-per-model foo.yaml=10,bar.yaml=3' into a dict."""
    if not spec:
        return None
    out = {}
    for item in spec.split(','):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition('=')
        out[k.strip()] = int(v.strip())
    return out


def main():
    parser = argparse.ArgumentParser(description="Run all configs end-to-end.")
    parser.add_argument('--skip-eval', action='store_true',
                        help="Train only; skip Phase 3 evaluation.")
    parser.add_argument('--only', default=None,
                        help="Comma-separated config filenames to include.")
    parser.add_argument('--db', default=None)
    parser.add_argument('--results-dir', default=None)
    parser.add_argument('--n-runs', type=int, default=1,
                        help="Seeds per config (default 1 preserves original behavior).")
    parser.add_argument('--base-seed', type=int, default=None,
                        help="First seed in the sweep. Defaults to each config's own random_state.")
    parser.add_argument('--n-runs-per-model', default=None,
                        help="Per-config overrides, e.g. 'mixture_vae.yaml=10,spectral_hmm.yaml=5'.")
    args = parser.parse_args()
    run_all(skip_eval=args.skip_eval, only=args.only,
            db_path=args.db, results_dir=args.results_dir,
            n_runs=args.n_runs, base_seed=args.base_seed,
            n_runs_per_model=_parse_per_model(args.n_runs_per_model))


if __name__ == '__main__':
    main()
