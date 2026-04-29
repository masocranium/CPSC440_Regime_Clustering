"""Model 9: Autoencoder + Gaussian Mixture Model (deep deterministic + soft static).

Embed FRED-MD features with a plain deterministic autoencoder, then fit GMM
on the latent space with BIC-based model selection over (covariance_type, k).
Reuses `pca_gmm.fit_pca_gmm` to keep the clustering step identical to the
linear baseline — the only thing that changes is the feature-learning stage.
"""
import numpy as np

from . import pca_gmm
from .autoencoder import train_autoencoder


def fit_ae_gmm(X, latent_dim=10, hidden_dims=(128, 64),
               n_epochs=200, lr=1e-3, batch_size=64, weight_decay=0.0,
               temporal_lambda=0.0, grad_clip_norm=5.0, ae_random_state=42,
               k_range=range(2, 7), gmm_random_state=42,
               covariance_type='diag', n_init=20, max_iter=500,
               tol=1e-3, reg_covar=1e-6, init_params='kmeans'):
    """Train AE → fit GMM on the latent embedding. Returns (best_result, all_results)."""
    ae_model, Z_df, history = train_autoencoder(
        X, latent_dim=latent_dim, hidden_dims=hidden_dims,
        n_epochs=n_epochs, lr=lr, batch_size=batch_size, weight_decay=weight_decay,
        temporal_lambda=temporal_lambda, grad_clip_norm=grad_clip_norm,
        random_state=ae_random_state,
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

    # Attach the AE artifacts so downstream persistence / diagnostics can see them.
    best.update({
        'ae_model': ae_model,
        'Z': Z_df,
        'ae_history': history,
        'latent_dim': latent_dim,
        'n_clusters': int(np.asarray(best['labels']).max() + 1)
                      if len(np.unique(best['labels'])) else 0,
        'final_recon': history['recon'][-1] if history['recon'] else None,
    })
    return best, all_results
