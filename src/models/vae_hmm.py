"""Model 12: Variational Autoencoder + Gaussian HMM
(deep probabilistic, Gaussian prior + temporal).

Embed FRED-MD features with a standard-Gaussian-prior VAE, then fit a Gaussian
HMM on the posterior-mean latent with BIC-based selection over (covariance_type,
n_states). Temporal stickiness priors (from `configs/vae_hmm.yaml`) carry over
from the linear HMM.
"""
import numpy as np

from . import gaussian_hmm
from .vae import train_vae


def fit_vae_hmm(X, latent_dim=10, hidden_dims=(128, 64),
                n_epochs=200, lr=1e-3, batch_size=64, weight_decay=0.0,
                beta_max=1.0, beta_warmup_epochs=50,
                temporal_lambda=0.0, grad_clip_norm=5.0, vae_random_state=42,
                n_states_range=range(2, 6), covariance_type='diag',
                n_iter=200, tolerance=1e-4, n_restarts=5,
                hmm_random_state=42,
                transmat_diag_prior=50.0, transmat_offdiag_prior=1.0,
                startprob_prior=1.0):
    """Train VAE → fit Gaussian HMM on the posterior-mean latent. Returns (best_result, all_results)."""
    vae_model, Z_df, history = train_vae(
        X, latent_dim=latent_dim, hidden_dims=hidden_dims,
        n_epochs=n_epochs, lr=lr, batch_size=batch_size, weight_decay=weight_decay,
        beta_max=beta_max, beta_warmup_epochs=beta_warmup_epochs,
        temporal_lambda=temporal_lambda, grad_clip_norm=grad_clip_norm,
        random_state=vae_random_state,
    )

    best, all_results = gaussian_hmm.fit_gaussian_hmm(
        Z_df,
        n_states_range=n_states_range,
        random_state=hmm_random_state,
        n_iter=n_iter,
        covariance_type=covariance_type,
        n_restarts=n_restarts,
        tolerance=tolerance,
        transmat_diag_prior=transmat_diag_prior,
        transmat_offdiag_prior=transmat_offdiag_prior,
        startprob_prior=startprob_prior,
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
