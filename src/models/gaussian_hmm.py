"""Model 4: Gaussian HMM"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def _build_transmat_prior(n, diag, offdiag):
    """Dirichlet pseudo-counts: diagonal biases self-transitions (stickiness)."""
    prior = np.full((n, n), float(offdiag))
    np.fill_diagonal(prior, float(diag))
    return prior


def fit_gaussian_hmm(Z, n_states_range=range(2, 6), random_state=42, n_iter=200,
                     covariance_type='full', n_restarts=5, tolerance=1e-4,
                     transmat_diag_prior=50.0, transmat_offdiag_prior=1.0,
                     startprob_prior=1.0):
    """
    Fit Gaussian HMM on PCA-reduced data. Select states by BIC.

    Dirichlet priors (pseudo-counts added during M-step):
      - transmat_diag_prior / offdiag_prior: stickiness on self-transitions.
        A prior of 1 is equivalent to MLE; higher diagonal values encourage
        states to persist (fewer spurious regime switches).
      - startprob_prior: scalar pseudo-count on initial state distribution.
    Returns best model and all results.
    """
    if isinstance(covariance_type, str):
        covariance_type = [covariance_type]

    # `random_state: null` is a valid config value — fall back to a deterministic
    # offset so each restart still gets a distinct seed (hmmlearn does not accept None).
    base_seed = int(random_state) if random_state is not None else 42

    results = {}
    for cov_type in covariance_type:
        for n in n_states_range:
            best_ll = -np.inf
            best_model = None

            transmat_prior = _build_transmat_prior(n, transmat_diag_prior, transmat_offdiag_prior)

            # Multiple random restarts
            for seed in range(n_restarts):
                try:
                    hmm = GaussianHMM(
                        n_components=n,
                        covariance_type=cov_type,
                        n_iter=n_iter,
                        random_state=base_seed + seed,
                        tol=tolerance,
                        transmat_prior=transmat_prior,
                        startprob_prior=startprob_prior,
                    )
                    hmm.fit(Z.values)
                    ll = hmm.score(Z.values)
                    if ll > best_ll:
                        best_ll = ll
                        best_model = hmm
                except Exception:
                    continue

            if best_model is None:
                continue
            
            # calculate n_params based on cov_type for BIC penalty
            if cov_type == 'full':
                cov_params = n * Z.shape[1] * (Z.shape[1] + 1) // 2
            elif cov_type == 'diag':
                cov_params = n * Z.shape[1]
            elif cov_type == 'tied':
                cov_params = Z.shape[1] * (Z.shape[1] + 1) // 2
            elif cov_type == 'spherical':
                cov_params = n
            else:
                cov_params = n * Z.shape[1] # fallback to diag
                
            n_params = n * Z.shape[1] + cov_params + n * (n - 1) + (n - 1)
            
            bic = -2 * best_ll + n_params * np.log(len(Z))
            aic = -2 * best_ll + 2 * n_params

            labels = best_model.predict(Z.values)
            probs = best_model.predict_proba(Z.values)

            config = (cov_type, n)
            results[config] = {
                'model': best_model,
                'labels': labels,
                'probabilities': probs,
                'log_likelihood': best_ll,
                'bic': bic,
                'aic': aic,
                'transmat': best_model.transmat_,
                'startprob': best_model.startprob_,
                'means': best_model.means_,
                'covars': best_model.covars_,
                'converged': best_model.monitor_.converged,
                'n_iter': best_model.monitor_.iter,
            }

    if not results:
        raise RuntimeError("All HMM fits failed")

    best_config = min(results, key=lambda k: results[k]['bic'])
    return results[best_config], results


def get_regime_probabilities(model_result, Z):
    probs = model_result['model'].predict_proba(Z.values)
    cols = [f'regime_{i}' for i in range(probs.shape[1])]
    return pd.DataFrame(probs, index=Z.index, columns=cols)


def predict_regimes(model_result, Z):
    labels = model_result['model'].predict(Z.values)
    return pd.Series(labels, index=Z.index, name='regime')
