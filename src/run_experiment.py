"""Phase 1 + Phase 2 experiment runner.

Loads a config YAML, applies the FRED-MD transformation pipeline, persists
the feature set and model hyperparameters to SQL, fits the model, and writes
per-model results + regime sequences back to the database.

Usage
-----
    python -m src.run_experiment --config configs/baseline.yaml
    python -m src.run_experiment --config configs/spectral_hmm.yaml --db runs.db
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_loader import load_config
from data_loader import load_and_transform, build_multiclass_regime_labels, load_nber_recessions
from preprocessor import preprocess_data
from db import DBUtils

from models import (
    baseline_pca_kmeans,
    pca_gmm,
    lda_kmeans,
    qda_kmeans,
    gaussian_hmm,
    kernel_pca_kmeans,
    spectral_hmm,
    mixture_vae,
)


RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))


def _override_seed(obj, seed):
    """Recursively overwrite every `random_state` entry in a config-like dict.

    Multi-seed evaluation hinges on every stochastic component (KMeans, GMM,
    HMM restarts, VAE init, spectral Laplacian eigendecomp tiebreakers)
    seeing the same seed, so walk the whole tree instead of hard-coding paths.
    """
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if k == 'random_state':
                obj[k] = int(seed)
            else:
                _override_seed(v, seed)
    elif isinstance(obj, list):
        for item in obj:
            _override_seed(item, seed)


# ---- Preprocessing dispatch ----

def _preprocess(transformed, prep_cfg):
    """Scale + winsorize (+ optional PCA) per the config's preprocessing block."""
    return preprocess_data(
        transformed,
        use_pca='pca_variance' in prep_cfg,
        pca_variance=prep_cfg.get('pca_variance', 0.95),
        winsor_sigma=prep_cfg.get('winsor_sigma', 5.0),
    )


# ---- Model runners: each returns a dict with a uniform schema ----
#
# The returned dict always contains:
#   model_name : str        (for the DB persister)
#   best       : dict       (per-model best_result)
#   dates      : DatetimeIndex
#   labels     : np.ndarray (hard regime labels)
#   Z          : pd.DataFrame (latent embedding used by the clustering step)
#   probs      : np.ndarray | None (regime posteriors if available)
#
# Additional model-specific fields are kept on `best` and forwarded to the
# model-specific save function in _persist_model_result.

def _run_baseline(cfg, X_preprocessed):
    kcfg = cfg['kmeans']
    best, _ = baseline_pca_kmeans.fit_pca_kmeans(
        X_preprocessed,
        k_range=kcfg['k_range'],
        random_state=kcfg['random_state'],
    )
    return {
        'best': best,
        'dates': X_preprocessed.index,
        'labels': best['labels'],
        'Z': X_preprocessed,
        'probs': None,
    }


def _run_pca_gmm(cfg, X_preprocessed):
    gcfg = cfg['gmm']
    best, _ = pca_gmm.fit_pca_gmm(
        X_preprocessed,
        k_range=gcfg['k_range'],
        random_state=gcfg['random_state'],
        covariance_type=gcfg['covariance_type'],
        n_init=gcfg['n_init'],
        max_iter=gcfg['max_iter'],
    )
    return {
        'best': best,
        'dates': X_preprocessed.index,
        'labels': best['labels'],
        'Z': X_preprocessed,
        'probs': best['probabilities'],
    }


def _run_lda_kmeans(cfg, X_preprocessed, class_labels):
    lcfg = cfg['lda']
    kcfg = cfg['kmeans']
    mode = lcfg['mode']

    cv_cfg = cfg.get('temporal_cv', {})
    temporal_cv_split = cv_cfg.get('split_date') if cv_cfg.get('enabled') else None

    best, _, cv_results = lda_kmeans.fit_lda_kmeans(
        X_preprocessed, class_labels,
        mode=mode,
        k_range=kcfg['k_range'],
        n_init=kcfg['n_init'],
        max_iter=kcfg['max_iter'],
        random_state=kcfg['random_state'],
        temporal_cv_split=temporal_cv_split,
    )
    return {
        'best': best,
        'cv_results': cv_results,
        'dates': best['Z_lda'].index,
        'labels': best['labels'],
        'Z': best['Z_lda'],
        'probs': None,
    }


def _run_qda_kmeans(cfg, X_preprocessed, class_labels):
    qcfg = cfg['qda']
    kcfg = cfg['kmeans']
    mode = qcfg['mode']

    cv_cfg = cfg.get('temporal_cv', {})
    temporal_cv_split = cv_cfg.get('split_date') if cv_cfg.get('enabled') else None

    best, _, cv_results = qda_kmeans.fit_qda_kmeans(
        X_preprocessed, class_labels,
        mode=mode,
        k_range=kcfg['k_range'],
        n_init=kcfg['n_init'],
        max_iter=kcfg['max_iter'],
        random_state=kcfg['random_state'],
        temporal_cv_split=temporal_cv_split,
    )
    return {
        'best': best,
        'cv_results': cv_results,
        'dates': best['Z_qda'].index,
        'labels': best['labels'],
        'Z': best['Z_qda'],
        'probs': None,
    }


def _run_gaussian_hmm(cfg, X_preprocessed):
    hcfg = cfg['hmm']
    best, _ = gaussian_hmm.fit_gaussian_hmm(
        X_preprocessed,
        n_states_range=hcfg['n_states_range'],
        random_state=hcfg['random_state'],
        n_iter=hcfg['n_iter'],
        covariance_type=hcfg['covariance_type'],
        n_restarts=hcfg['n_restarts'],
        tolerance=float(hcfg['tolerance']),
    )
    return {
        'best': best,
        'dates': X_preprocessed.index,
        'labels': best['labels'],
        'Z': X_preprocessed,
        'probs': best['probabilities'],
    }


def _run_kernel_pca(cfg, X_preprocessed):
    kpcfg = cfg['kernel_pca']
    kcfg = cfg['kmeans']
    best, _ = kernel_pca_kmeans.fit_kernel_pca_kmeans(
        X_preprocessed,
        n_components_list=kpcfg['n_components_list'],
        kernels=kpcfg['kernels'],
        k_range=kcfg['k_range'],
        n_init=kcfg['n_init'],
        max_iter=kcfg['max_iter'],
        random_state=kpcfg['random_state'],
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': None,
    }


def _run_spectral_hmm(cfg, X_preprocessed):
    rcfg = cfg['rolling_features']
    scfg = cfg['similarity']
    pcfg = cfg['spectral']
    best, _ = spectral_hmm.fit_spectral_hmm(
        X_preprocessed,
        window_sizes=tuple(rcfg['window_sizes']),
        stats=tuple(rcfg['stats']),
        pca_components=rcfg['pca_components'],
        local_scaling_k=scfg['local_scaling_k'],
        k_range=pcfg['k_range'],
        random_state=pcfg['random_state'],
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': None,
    }


def _run_mixture_vae(cfg, X_preprocessed):
    acfg = cfg['architecture']
    tcfg = cfg['training']
    lcfg = cfg['loss']
    best = mixture_vae.fit_mixture_vae(
        X_preprocessed,
        latent_dim=acfg['latent_dim'],
        n_clusters=acfg['n_clusters'],
        hidden_dims=acfg['hidden_dims'],
        n_epochs=tcfg['n_epochs'],
        lr=tcfg['learning_rate'],
        beta_max=lcfg['beta_max'],
        beta_warmup=lcfg['beta_warmup_epochs'],
        temporal_lambda=lcfg['temporal_lambda'],
        batch_size=tcfg['batch_size'],
        random_state=tcfg['random_state'],
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': best['probabilities'],
    }


MODEL_DISPATCH = {
    'PCA+KMeans': _run_baseline,
    'PCA+GMM': _run_pca_gmm,
    'LDA+KMeans': _run_lda_kmeans,
    'QDA+KMeans': _run_qda_kmeans,
    'GaussianHMM': _run_gaussian_hmm,
    'KernelPCA+KMeans': _run_kernel_pca,
    'SC-HMM': _run_spectral_hmm,
    'MixtureVAE': _run_mixture_vae,
}


# ---- Persistence ----

def _persist_model_result(run_id, model_name, results, db_path):
    """Write model-specific outputs to the appropriate results_* table."""
    best = results['best']

    if model_name == 'PCA+KMeans':
        DBUtils.save_kmeans_result(
            run_id,
            inertia=best['inertia'],
            silhouette_score=best['silhouette'],
            centroids=best['centroids'],
            converged=True,
            n_iter=best['n_iter'],
            db_path=db_path,
        )
    elif model_name == 'PCA+GMM':
        DBUtils.save_gmm_result(
            run_id,
            log_likelihood=best['log_likelihood'],
            bic=best['bic'],
            aic=best['aic'],
            covariance_type=best['model'].covariance_type,
            n_components=best['model'].n_components,
            converged=best['converged'],
            db_path=db_path,
        )
    elif model_name == 'LDA+KMeans':
        cv = results.get('cv_results') or {}
        DBUtils.save_lda_result(
            run_id,
            mode=best['mode'],
            n_discriminants=best['Z_lda'].shape[1],
            silhouette_score=best['silhouette'],
            best_k=best['model_km'].n_clusters,
            cv_best_k_train=cv.get('best_k_train'),
            cv_train_silhouette=cv.get('train_silhouette'),
            db_path=db_path,
        )
    elif model_name == 'QDA+KMeans':
        cv = results.get('cv_results') or {}
        DBUtils.save_qda_result(
            run_id,
            mode=best['mode'],
            n_features=best['Z_qda'].shape[1],
            silhouette_score=best['silhouette'],
            best_k=best['model_km'].n_clusters,
            cv_best_k_train=cv.get('best_k_train'),
            cv_train_silhouette=cv.get('train_silhouette'),
            db_path=db_path,
        )
    elif model_name == 'GaussianHMM':
        DBUtils.save_gaussian_hmm_result(
            run_id,
            model=best['model'],
            bic=best['bic'],
            aic=best['aic'],
            log_likelihood=best['log_likelihood'],
            db_path=db_path,
        )
    elif model_name == 'KernelPCA+KMeans':
        # Kernel PCA shares the results_kmeans table; kernel/n_components/gamma
        # live in model_configs.hyperparameters (JSON).
        DBUtils.save_kmeans_result(
            run_id,
            inertia=None,
            silhouette_score=best['silhouette'],
            centroids=best['model_km'].cluster_centers_,
            converged=True,
            n_iter=best['model_km'].n_iter_,
            db_path=db_path,
        )
    elif model_name == 'SC-HMM':
        eigengaps = np.diff(best['eigenvalues'][:21])
        DBUtils.save_spectral_hmm_result(
            run_id,
            n_clusters=best['n_clusters'],
            silhouette_score=best['silhouette'],
            eigenvalues=best['eigenvalues'][:50],
            eigengaps=eigengaps,
            startprob=best['startprob'],
            trans_mat=best['transmat'],
            means=best['means'],
            covars=best['covars'],
            db_path=db_path,
        )
    elif model_name == 'MixtureVAE':
        DBUtils.save_mixture_vae_result(
            run_id,
            final_elbo=best['final_elbo'],
            reconstruction_loss=best['final_recon'],
            kl_divergence=best['final_kl'],
            temporal_loss=best['history']['temporal'][-1] if best['history']['temporal'] else None,
            latent_dim=best['latent_dim'],
            n_clusters=best['n_clusters'],
            n_epochs=len(best['history']['total']),
            db_path=db_path,
        )
    else:
        raise ValueError(f"No persister configured for model {model_name!r}")


def _cache_embedding(run_id, results, results_dir):
    """Persist the latent embedding + labels to disk for downstream evaluation.

    SQL holds scalar metrics and small arrays (transmat, eigenvalues, etc.).
    The latent Z and per-observation probabilities are too large to store
    cleanly in SQLite, so they go on disk keyed by run_id.
    """
    run_dir = os.path.join(results_dir, f'run_{run_id}')
    os.makedirs(run_dir, exist_ok=True)

    Z = results['Z']
    dates = results['dates']
    labels = np.asarray(results['labels'])
    probs = results['probs']

    np.savez(
        os.path.join(run_dir, 'embedding.npz'),
        Z=Z.values if hasattr(Z, 'values') else np.asarray(Z),
        columns=np.array(list(Z.columns) if hasattr(Z, 'columns') else []),
        dates=np.array([str(d) for d in dates]),
        labels=labels,
        probs=np.asarray(probs) if probs is not None else np.empty(0),
    )


# ---- Top-level entry point ----

def run_experiment(config_path, db_path=None, results_dir=None, seed_override=None):
    """Execute Phase 1 + Phase 2 for a single config file. Returns run_id.

    If `seed_override` is provided, every `random_state` in the loaded config
    is replaced, and it is also recorded under cfg['seed'] so each seeded run
    hashes to a distinct model_config_id in the DB.
    """
    if results_dir is None:
        results_dir = RESULTS_DIR

    DBUtils.init_db(db_path)

    cfg = load_config(os.path.basename(config_path))
    model_name = cfg['model_name']
    if model_name not in MODEL_DISPATCH:
        raise ValueError(f"Unknown model_name {model_name!r} in {config_path}")

    if seed_override is not None:
        _override_seed(cfg, int(seed_override))
        cfg['seed'] = int(seed_override)

    # -- Phase 1: transforms + feature-set hashing --
    transformed, tcodes_used = load_and_transform()
    feature_set_id = DBUtils.get_or_create_feature_set(
        features_list=list(transformed.columns),
        transformations_dict={c: str(tc) for c, tc in tcodes_used.items()},
        db_path=db_path,
    )

    X_preprocessed = _preprocess(transformed, cfg.get('preprocessing', {}))

    # -- Phase 2: config + run records --
    model_config_id = DBUtils.get_or_create_model_config(model_name, cfg, db_path=db_path)
    run_id = DBUtils.create_run(
        model_config_id, feature_set_id,
        data_start_date=str(X_preprocessed.index[0].date()),
        data_end_date=str(X_preprocessed.index[-1].date()),
        db_path=db_path,
    )

    print(f"[run_experiment] model={model_name} feature_set_id={feature_set_id} "
          f"model_config_id={model_config_id} run_id={run_id}")

    # -- Train --
    if model_name in ('LDA+KMeans', 'QDA+KMeans'):
        model_cls = cfg.get('lda') or cfg.get('qda')
        mode = model_cls['mode']
        if mode == 'binary':
            class_labels = load_nber_recessions(transformed).loc[X_preprocessed.index]
        elif mode == 'multiclass':
            class_labels = build_multiclass_regime_labels(transformed).loc[X_preprocessed.index]
        else:
            raise ValueError(f"Unknown mode {mode!r}")
            
        if model_name == 'LDA+KMeans':
            results = _run_lda_kmeans(cfg, X_preprocessed, class_labels)
        else:
            results = _run_qda_kmeans(cfg, X_preprocessed, class_labels)
    else:
        results = MODEL_DISPATCH[model_name](cfg, X_preprocessed)

    # -- Persist --
    _persist_model_result(run_id, model_name, results, db_path)
    DBUtils.save_regime_sequences(
        run_id,
        dates=results['dates'],
        labels=results['labels'],
        probabilities=results['probs'],
        db_path=db_path,
    )
    _cache_embedding(run_id, results, results_dir)

    print(f"[run_experiment] run_id={run_id} complete "
          f"({len(results['labels'])} observations, "
          f"k={len(np.unique(results['labels']))})")
    return run_id


def main():
    parser = argparse.ArgumentParser(description="Run a single regime-modeling experiment.")
    parser.add_argument('--config', required=True, help="Path to a configs/*.yaml file.")
    parser.add_argument('--db', default=None, help="Optional SQLite path (defaults to ../runs.db).")
    parser.add_argument('--results-dir', default=None,
                        help="Optional results directory (defaults to ../results).")
    parser.add_argument('--seed', type=int, default=None,
                        help="Override every random_state in the config with this seed.")
    args = parser.parse_args()
    run_experiment(args.config, db_path=args.db, results_dir=args.results_dir,
                   seed_override=args.seed)


if __name__ == '__main__':
    main()
