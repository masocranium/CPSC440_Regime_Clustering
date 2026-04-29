"""Model 14: Factor Analysis + Gaussian HMM.

Project FRED-MD features onto a low-dimensional factor space with
`sklearn.decomposition.FactorAnalysis`, then fit a Gaussian HMM on the factor
scores with BIC-based selection over (covariance_type, n_states). Reuses
`gaussian_hmm.fit_gaussian_hmm` so regime persistence (stickiness priors) and
Dirichlet regularization match the linear HMM baseline.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

from . import gaussian_hmm


def fit_fa_hmm(X, latent_dim=10,
               fa_max_iter=1000, fa_tolerance=1e-2, fa_random_state=42,
               n_states_range=range(2, 6), covariance_type='diag',
               n_iter=200, tolerance=1e-4, n_restarts=5,
               hmm_random_state=42,
               transmat_diag_prior=50.0, transmat_offdiag_prior=1.0,
               startprob_prior=1.0):
    """Fit FactorAnalysis → Gaussian HMM on the factor scores. Returns (best_result, all_results)."""
    fa = FactorAnalysis(
        n_components=latent_dim,
        max_iter=fa_max_iter,
        tol=fa_tolerance,
        random_state=fa_random_state,
    )
    X_values = X.values if hasattr(X, 'values') else np.asarray(X)
    Z = fa.fit_transform(X_values)
    index = X.index if hasattr(X, 'index') else None
    cols = [f'factor_{i}' for i in range(latent_dim)]
    Z_df = pd.DataFrame(Z, index=index, columns=cols)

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
        'fa_model': fa,
        'Z': Z_df,
        'latent_dim': latent_dim,
        'n_clusters': int(np.asarray(best['labels']).max() + 1)
                      if len(np.unique(best['labels'])) else 0,
        'fa_loglike': float(fa.loglike_[-1]) if hasattr(fa, 'loglike_') and len(fa.loglike_) else None,
        'fa_noise_variance': fa.noise_variance_,
    })
    return best, all_results
