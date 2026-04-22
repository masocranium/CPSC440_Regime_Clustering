"""Model 11: Variational Autoencoder + Gaussian Mixture Model
(deep probabilistic, Gaussian prior + soft static).

Embed FRED-MD features with a standard-Gaussian-prior VAE, then fit GMM on
the posterior-mean latent with BIC-based selection over (covariance_type, k).
Complements MixtureVAE (learned mixture prior trained jointly) by explicitly
separating the manifold step from the cluster step.
"""
import numpy as np

from . import pca_gmm
from .vae import train_vae


def fit_vae_gmm(X, latent_dim=10, hidden_dims=(128, 64),
                n_epochs=200, lr=1e-3, batch_size=64, weight_decay=0.0,
                beta_max=1.0, beta_warmup_epochs=50,
                temporal_lambda=0.0, grad_clip_norm=5.0, vae_random_state=42,
                k_range=range(2, 7), gmm_random_state=42,
                covariance_type='diag', n_init=20, max_iter=500,
                tol=1e-3, reg_covar=1e-6, init_params='kmeans'):
    """Train VAE → fit GMM on the posterior-mean latent. Returns (best_result, all_results)."""
    vae_model, Z_df, history = train_vae(
        X, latent_dim=latent_dim, hidden_dims=hidden_dims,
        n_epochs=n_epochs, lr=lr, batch_size=batch_size, weight_decay=weight_decay,
        beta_max=beta_max, beta_warmup_epochs=beta_warmup_epochs,
        temporal_lambda=temporal_lambda, grad_clip_norm=grad_clip_norm,
        random_state=vae_random_state,
    )

    best, all_results = pca_gmm.fit_pca_gmm(
        Z_df,
        k_range=k_range,
        random_state=gmm_random_state,
        covariance_type=covariance_type,
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        reg_covar=reg_covar,
        init_params=init_params,
    )

    best.update({
        'vae_model': vae_model,
        'Z': Z_df,
        'vae_history': history,
        'latent_dim': latent_dim,
        'n_clusters': int(np.asarray(best['labels']).max() + 1)
                      if len(np.unique(best['labels'])) else 0,
        'final_elbo': history['total'][-1] if history['total'] else None,
        'final_recon': history['recon'][-1] if history['recon'] else None,
        'final_kl': history['kl'][-1] if history['kl'] else None,
    })
    return best, all_results
