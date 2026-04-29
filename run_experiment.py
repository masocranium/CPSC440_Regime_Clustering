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
import copy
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
    diffusion_map_kmeans,
    ae_gmm,
    ae_hmm,
    vae_gmm,
    vae_hmm,
    fa_hmm,
)


RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))


def _pin_k(cfg_section, range_key, pinned_key='k'):
    """If cfg_section has a non-null `pinned_key`, collapse the range to [k].

    Lets a config say `k: 3` to train one model at K=3 instead of sweeping
    the full `k_range`. Inner selection (n_restarts, n_init) is unchanged,
    so you still get the best initialization at that K.
    """
    pinned = cfg_section.get(pinned_key) if isinstance(cfg_section, dict) else None
    if pinned is not None:
        return [int(pinned)]
    return cfg_section[range_key]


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
        k_range=_pin_k(kcfg, 'k_range'),
        random_state=kcfg.get('random_state'),
        n_init=kcfg.get('n_init', 20),
        max_iter=kcfg.get('max_iter', 500),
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
        k_range=_pin_k(gcfg, 'k_range'),
        random_state=gcfg.get('random_state'),
        covariance_type=gcfg['covariance_type'],
        n_init=gcfg.get('n_init', 20),
        max_iter=gcfg.get('max_iter', 1500),
        tol=float(gcfg.get('tol', 1e-3)),
        reg_covar=float(gcfg.get('reg_covar', 1e-6)),
        init_params=gcfg.get('init_params', 'kmeans'),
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
        k_range=_pin_k(kcfg, 'k_range'),
        n_init=kcfg.get('n_init', 20),
        max_iter=kcfg.get('max_iter', 500),
        random_state=kcfg.get('random_state'),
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
        k_range=_pin_k(kcfg, 'k_range'),
        n_init=kcfg.get('n_init', 20),
        max_iter=kcfg.get('max_iter', 500),
        random_state=kcfg.get('random_state'),
        temporal_cv_split=temporal_cv_split,
        reg_param=float(qcfg.get('reg_param', 0.1)),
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
        n_states_range=_pin_k(hcfg, 'n_states_range'),
        random_state=hcfg['random_state'],
        n_iter=hcfg['n_iter'],
        covariance_type=hcfg['covariance_type'],
        n_restarts=hcfg['n_restarts'],
        tolerance=float(hcfg['tolerance']),
        transmat_diag_prior=float(hcfg.get('transmat_diag_prior', 50.0)),
        transmat_offdiag_prior=float(hcfg.get('transmat_offdiag_prior', 1.0)),
        startprob_prior=float(hcfg.get('startprob_prior', 1.0)),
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
    ppcfg = cfg.get('post_process', {})
    best, _ = kernel_pca_kmeans.fit_kernel_pca_kmeans(
        X_preprocessed,
        n_components_list=kpcfg['n_components_list'],
        kernels=kpcfg['kernels'],
        k_range=_pin_k(kcfg, 'k_range'),
        n_init=kcfg.get('n_init', 20),
        max_iter=kcfg.get('max_iter', 500),
        random_state=kpcfg.get('random_state'),
        gamma_strategy=kpcfg.get('gamma_strategy', 'median'),
        gamma_multipliers=kpcfg.get('gamma_multipliers', [1.0]),
        poly_degree=int(kpcfg.get('poly_degree', 3)),
        min_regime_duration=ppcfg.get('min_regime_duration'),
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
    ppcfg = cfg.get('post_process', {})
    best, _ = spectral_hmm.fit_spectral_hmm(
        X_preprocessed,
        window_sizes=tuple(rcfg['window_sizes']),
        stats=tuple(rcfg['stats']),
        pca_components=rcfg['pca_components'],
        local_scaling_k=scfg['local_scaling_k'],
        temporal_weight_tau=scfg.get('temporal_weight_tau'),
        laplacian_type=pcfg.get('laplacian_type', 'random_walk'),
        n_eigenvectors=pcfg.get('n_eigenvectors'),
        eigengap_threshold=float(pcfg.get('eigengap_threshold', 0.1)),
        min_regime_duration=ppcfg.get('min_regime_duration'),
        k_range=_pin_k(pcfg, 'k_range'),
        random_state=pcfg.get('random_state'),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': None,
    }


def _run_diffusion_map(cfg, X_preprocessed):
    dcfg = cfg['diffusion_map']
    kcfg = cfg['kmeans']
    ppcfg = cfg.get('post_process', {})
    best, _ = diffusion_map_kmeans.fit_diffusion_map_kmeans(
        X_preprocessed,
        n_components_list=dcfg['n_components_list'],
        alpha=float(dcfg.get('alpha', 1.0)),
        t=int(dcfg.get('t', 1)),
        epsilon=dcfg.get('epsilon'),
        k_range=_pin_k(kcfg, 'k_range'),
        n_init=kcfg.get('n_init', 20),
        max_iter=kcfg.get('max_iter', 500),
        random_state=kcfg.get('random_state') or dcfg.get('random_state'),
        min_regime_duration=ppcfg.get('min_regime_duration'),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': None,
    }


def _run_ae_gmm(cfg, X_preprocessed):
    acfg = cfg['autoencoder']
    tcfg = cfg['training']
    gcfg = cfg['gmm']
    best, _ = ae_gmm.fit_ae_gmm(
        X_preprocessed,
        latent_dim=acfg['latent_dim'],
        hidden_dims=tuple(acfg['hidden_dims']),
        n_epochs=tcfg['n_epochs'],
        lr=float(tcfg['learning_rate']),
        batch_size=tcfg['batch_size'],
        weight_decay=float(tcfg.get('weight_decay', 0.0)),
        temporal_lambda=float(tcfg.get('temporal_lambda', 0.0)),
        grad_clip_norm=float(tcfg.get('grad_clip_norm', 5.0)),
        ae_random_state=tcfg.get('random_state'),
        k_range=_pin_k(gcfg, 'k_range'),
        gmm_random_state=gcfg.get('random_state'),
        covariance_type=gcfg['covariance_type'],
        n_init=gcfg.get('n_init', 20),
        max_iter=gcfg.get('max_iter', 1500),
        tol=float(gcfg.get('tol', 1e-3)),
        reg_covar=float(gcfg.get('reg_covar', 1e-6)),
        init_params=gcfg.get('init_params', 'kmeans'),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': best['probabilities'],
    }


def _run_ae_hmm(cfg, X_preprocessed):
    acfg = cfg['autoencoder']
    tcfg = cfg['training']
    hcfg = cfg['hmm']
    best, _ = ae_hmm.fit_ae_hmm(
        X_preprocessed,
        latent_dim=acfg['latent_dim'],
        hidden_dims=tuple(acfg['hidden_dims']),
        n_epochs=tcfg['n_epochs'],
        lr=float(tcfg['learning_rate']),
        batch_size=tcfg['batch_size'],
        weight_decay=float(tcfg.get('weight_decay', 0.0)),
        temporal_lambda=float(tcfg.get('temporal_lambda', 0.0)),
        grad_clip_norm=float(tcfg.get('grad_clip_norm', 5.0)),
        ae_random_state=tcfg.get('random_state'),
        n_states_range=_pin_k(hcfg, 'n_states_range'),
        covariance_type=hcfg['covariance_type'],
        n_iter=hcfg['n_iter'],
        tolerance=float(hcfg['tolerance']),
        n_restarts=hcfg['n_restarts'],
        hmm_random_state=hcfg.get('random_state'),
        transmat_diag_prior=float(hcfg.get('transmat_diag_prior', 50.0)),
        transmat_offdiag_prior=float(hcfg.get('transmat_offdiag_prior', 1.0)),
        startprob_prior=float(hcfg.get('startprob_prior', 1.0)),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': best['probabilities'],
    }


def _run_vae_gmm(cfg, X_preprocessed):
    vcfg = cfg['vae']
    tcfg = cfg['training']
    gcfg = cfg['gmm']
    best, _ = vae_gmm.fit_vae_gmm(
        X_preprocessed,
        latent_dim=vcfg['latent_dim'],
        hidden_dims=tuple(vcfg['hidden_dims']),
        n_epochs=tcfg['n_epochs'],
        lr=float(tcfg['learning_rate']),
        batch_size=tcfg['batch_size'],
        weight_decay=float(tcfg.get('weight_decay', 0.0)),
        beta_max=float(tcfg.get('beta_max', 1.0)),
        beta_warmup_epochs=int(tcfg.get('beta_warmup_epochs', 50)),
        temporal_lambda=float(tcfg.get('temporal_lambda', 0.0)),
        grad_clip_norm=float(tcfg.get('grad_clip_norm', 5.0)),
        vae_random_state=tcfg.get('random_state'),
        k_range=_pin_k(gcfg, 'k_range'),
        gmm_random_state=gcfg.get('random_state'),
        covariance_type=gcfg['covariance_type'],
        n_init=gcfg.get('n_init', 20),
        max_iter=gcfg.get('max_iter', 1500),
        tol=float(gcfg.get('tol', 1e-3)),
        reg_covar=float(gcfg.get('reg_covar', 1e-6)),
        init_params=gcfg.get('init_params', 'kmeans'),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': best['probabilities'],
    }


def _run_vae_hmm(cfg, X_preprocessed):
    vcfg = cfg['vae']
    tcfg = cfg['training']
    hcfg = cfg['hmm']
    best, _ = vae_hmm.fit_vae_hmm(
        X_preprocessed,
        latent_dim=vcfg['latent_dim'],
        hidden_dims=tuple(vcfg['hidden_dims']),
        n_epochs=tcfg['n_epochs'],
        lr=float(tcfg['learning_rate']),
        batch_size=tcfg['batch_size'],
        weight_decay=float(tcfg.get('weight_decay', 0.0)),
        beta_max=float(tcfg.get('beta_max', 1.0)),
        beta_warmup_epochs=int(tcfg.get('beta_warmup_epochs', 50)),
        temporal_lambda=float(tcfg.get('temporal_lambda', 0.0)),
        grad_clip_norm=float(tcfg.get('grad_clip_norm', 5.0)),
        vae_random_state=tcfg.get('random_state'),
        n_states_range=_pin_k(hcfg, 'n_states_range'),
        covariance_type=hcfg['covariance_type'],
        n_iter=hcfg['n_iter'],
        tolerance=float(hcfg['tolerance']),
        n_restarts=hcfg['n_restarts'],
        hmm_random_state=hcfg.get('random_state'),
        transmat_diag_prior=float(hcfg.get('transmat_diag_prior', 50.0)),
        transmat_offdiag_prior=float(hcfg.get('transmat_offdiag_prior', 1.0)),
        startprob_prior=float(hcfg.get('startprob_prior', 1.0)),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': best['probabilities'],
    }


def _run_fa_hmm(cfg, X_preprocessed):
    fcfg = cfg['factor_analysis']
    hcfg = cfg['hmm']
    best, _ = fa_hmm.fit_fa_hmm(
        X_preprocessed,
        latent_dim=int(fcfg['latent_dim']),
        fa_max_iter=int(fcfg.get('max_iter', 1000)),
        fa_tolerance=float(fcfg.get('tolerance', 1e-2)),
        fa_random_state=fcfg.get('random_state'),
        n_states_range=_pin_k(hcfg, 'n_states_range'),
        covariance_type=hcfg['covariance_type'],
        n_iter=hcfg['n_iter'],
        tolerance=float(hcfg['tolerance']),
        n_restarts=hcfg['n_restarts'],
        hmm_random_state=hcfg.get('random_state'),
        transmat_diag_prior=float(hcfg.get('transmat_diag_prior', 50.0)),
        transmat_offdiag_prior=float(hcfg.get('transmat_offdiag_prior', 1.0)),
        startprob_prior=float(hcfg.get('startprob_prior', 1.0)),
    )
    return {
        'best': best,
        'dates': best['Z'].index,
        'labels': best['labels'],
        'Z': best['Z'],
        'probs': best['probabilities'],
    }


def _run_mixture_vae(cfg, X_preprocessed):
    acfg = cfg['architecture']
    tcfg = cfg['training']
    lcfg = cfg['loss']
    # `k` in architecture overrides n_clusters so the viz layer can pin a K.
    n_clusters = int(acfg['k']) if acfg.get('k') is not None else acfg['n_clusters']
    best = mixture_vae.fit_mixture_vae(
        X_preprocessed,
        latent_dim=acfg['latent_dim'],
        n_clusters=n_clusters,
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
    'DiffusionMap+KMeans': _run_diffusion_map,
    'AE+GMM': _run_ae_gmm,
    'AE+HMM': _run_ae_hmm,
    'VAE+GMM': _run_vae_gmm,
    'VAE+HMM': _run_vae_hmm,
    'FA+HMM': _run_fa_hmm,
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
            k=best['model'].n_clusters,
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
            k=best['model'].n_components,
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
            k=best['model_km'].n_clusters,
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
            k=best['model_km'].n_clusters,
            db_path=db_path,
        )
    elif model_name == 'GaussianHMM':
        DBUtils.save_gaussian_hmm_result(
            run_id,
            model=best['model'],
            bic=best['bic'],
            aic=best['aic'],
            log_likelihood=best['log_likelihood'],
            k=best['model'].n_components,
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
            k=best['model_km'].n_clusters,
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
            k=best['n_clusters'],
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
            k=best['n_clusters'],
            db_path=db_path,
        )
    elif model_name == 'DiffusionMap+KMeans':
        # DiffusionMap shares the results_kmeans table with the linear and
        # kernel variants; the diffusion hyperparameters are already captured
        # in model_configs.hyperparameters (JSON).
        DBUtils.save_kmeans_result(
            run_id,
            inertia=None,
            silhouette_score=best['silhouette'],
            centroids=best['model_km'].cluster_centers_,
            converged=True,
            n_iter=best['model_km'].n_iter_,
            k=best['n_clusters'],
            db_path=db_path,
        )
    elif model_name in ('AE+GMM', 'VAE+GMM'):
        # Deep-manifold GMMs reuse results_gmm. AE/VAE training diagnostics live
        # in model_configs.hyperparameters + the embedding.npz cache on disk.
        DBUtils.save_gmm_result(
            run_id,
            log_likelihood=best['log_likelihood'],
            bic=best['bic'],
            aic=best['aic'],
            covariance_type=best['model'].covariance_type,
            n_components=best['model'].n_components,
            converged=best['converged'],
            k=best['model'].n_components,
            db_path=db_path,
        )
    elif model_name in ('AE+HMM', 'VAE+HMM', 'FA+HMM'):
        DBUtils.save_gaussian_hmm_result(
            run_id,
            model=best['model'],
            bic=best['bic'],
            aic=best['aic'],
            log_likelihood=best['log_likelihood'],
            k=best['model'].n_components,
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

def _override_random_state(cfg, seed):
    """Recursively override every `random_state` key in the config with `seed`.

    Configs store `random_state` under varying nested sections (e.g. `kmeans`,
    `gmm`, `training`, `spectral`) — walking the tree keeps callers agnostic.
    The override flows through to the hyperparameters_hash so each seed is
    recorded as a distinct model_config_id.
    """
    cfg = copy.deepcopy(cfg)

    def _walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == 'random_state':
                    node[k] = int(seed)
                else:
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(cfg)
    return cfg


def _override_k(cfg, k):
    """Inject `k: <int>` into the config section that declares a K-range.

    Model sections are heterogeneous (`kmeans.k_range`, `hmm.n_states_range`,
    `spectral.k_range`, `architecture.n_clusters`, ...). We walk the tree and
    add a sibling `k` in any section that has one of those declarations. The
    downstream runners (_pin_k and the VAE special case) honor `k` when set.
    Affects the hyperparameters_hash so each K gets a distinct model_config_id.
    """
    cfg = copy.deepcopy(cfg)
    targets = ('k_range', 'n_states_range', 'n_clusters')

    def _walk(node):
        if isinstance(node, dict):
            if any(t in node for t in targets):
                node['k'] = int(k)
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(cfg)
    return cfg


def run_experiment(config_path, db_path=None, results_dir=None, seed_override=None, k_override=None):
    """Execute Phase 1 + Phase 2 for a single config file. Returns run_id.

    If `seed_override` is provided, every `random_state` in the config is
    replaced with that value before hashing/training. This lets callers do
    multi-seed sweeps without editing YAML files.

    LDA/QDA configs may set `mode: both`, which fans out into one binary run
    and one multiclass run; in that case a list of run_ids is returned.
    """
    if results_dir is None:
        results_dir = RESULTS_DIR

    DBUtils.init_db(db_path)

    cfg = load_config(os.path.basename(config_path))
    model_name = cfg['model_name']
    if model_name not in MODEL_DISPATCH:
        raise ValueError(f"Unknown model_name {model_name!r} in {config_path}")

    if seed_override is not None:
        cfg = _override_random_state(cfg, seed_override)
    if k_override is not None:
        cfg = _override_k(cfg, k_override)

    # Expand LDA/QDA `mode: both` into two runs (binary + multiclass). Each
    # submode gets its own model_config_id (distinct hyperparameters_hash) and
    # its own run_id + persisted results.
    mode_section = cfg.get('lda') or cfg.get('qda')
    if mode_section and str(mode_section.get('mode', '')).lower() == 'both':
        run_ids = []
        for submode in ('binary', 'multiclass'):
            cfg_sub = copy.deepcopy(cfg)
            sub_section = cfg_sub.get('lda') or cfg_sub.get('qda')
            sub_section['mode'] = submode
            run_ids.append(_execute_run(cfg_sub, db_path, results_dir))
        return run_ids

    return _execute_run(cfg, db_path, results_dir)


def _execute_run(cfg, db_path, results_dir):
    """Train, persist, and cache a single experiment from an already-resolved cfg."""
    model_name = cfg['model_name']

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
    parser.add_argument('--n-runs', type=int, default=None,
                        help="Number of seeds to sweep. Seeds are base_seed..base_seed+n_runs-1. "
                             "If unset, falls back to the `n_runs` field in the config (or 1).")
    parser.add_argument('--base-seed', type=int, default=None,
                        help="First seed in the sweep. If unset, the config's random_state is used "
                             "for the first run and subsequent runs use base+1, base+2, ...")
    args = parser.parse_args()

    # If --n-runs isn't specified, look for an `n_runs` field anywhere in the
    # config (each model section declares its own under kmeans/hmm/spectral/...).
    cfg_probe = load_config(os.path.basename(args.config))
    n_runs = args.n_runs if args.n_runs is not None else (_find_first(cfg_probe, 'n_runs') or 1)

    if n_runs <= 1 and args.base_seed is None:
        run_experiment(args.config, db_path=args.db, results_dir=args.results_dir)
        return

    base = args.base_seed
    if base is None:
        base = _find_first(cfg_probe, 'random_state') or 42

    for i in range(max(n_runs, 1)):
        seed = base + i
        print(f"\n--- seed {seed} ({i + 1}/{n_runs}) ---")
        run_experiment(args.config, db_path=args.db,
                       results_dir=args.results_dir, seed_override=seed)


def _find_first(cfg, key):
    """Return the first value for `key` anywhere in a nested config, else None."""
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if k == key:
                return v
            found = _find_first(v, key)
            if found is not None:
                return found
    elif isinstance(cfg, list):
        for item in cfg:
            found = _find_first(item, key)
            if found is not None:
                return found
    return None


if __name__ == '__main__':
    main()
