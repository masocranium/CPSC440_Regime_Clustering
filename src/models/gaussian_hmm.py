"""Model 4: Gaussian HMM"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def fit_gaussian_hmm(Z, n_states_range=range(2, 6), random_state=42, n_iter=200,
                     covariance_type='full', n_restarts=5, tolerance=1e-4):
    """
    Fit Gaussian HMM on PCA-reduced data. Select states by BIC.
    Returns best model and all results.
    """
    results = {}
    for n in n_states_range:
        best_ll = -np.inf
        best_model = None

        # Multiple random restarts
        for seed in range(n_restarts):
            try:
                hmm = GaussianHMM(
                    n_components=n,
                    covariance_type=covariance_type,
                    n_iter=n_iter,
                    random_state=random_state + seed,
                    tol=tolerance,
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

        n_params = n * Z.shape[1] + n * Z.shape[1] * (Z.shape[1] + 1) // 2 + n * n + n
        bic = -2 * best_ll + n_params * np.log(len(Z))
        aic = -2 * best_ll + 2 * n_params

        labels = best_model.predict(Z.values)
        probs = best_model.predict_proba(Z.values)

        results[n] = {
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

    best_n = min(results, key=lambda k: results[k]['bic'])
    return results[best_n], results


def get_regime_probabilities(model_result, Z):
    probs = model_result['model'].predict_proba(Z.values)
    cols = [f'regime_{i}' for i in range(probs.shape[1])]
    return pd.DataFrame(probs, index=Z.index, columns=cols)


def predict_regimes(model_result, Z):
    labels = model_result['model'].predict(Z.values)
    return pd.Series(labels, index=Z.index, name='regime')
