"""Model 9: QDA + K-Means (Supervised using Quadratic Boundaries)"""
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def _cluster_size_diagnostics(labels, k, stage=''):
    """Report cluster-size imbalance so silhouette scores can be interpreted.

    A silhouette of ~0.97 with a 5/95 split is geometrically trivial — the
    tiny minority cluster sits far from the dense majority. Print the raw
    counts and proportions so the reader can catch this in the logs.
    """
    labels = np.asarray(labels)
    counter = Counter(labels.tolist())
    counts = np.array([counter.get(i, 0) for i in range(k)])
    proportions = counts / max(len(labels), 1)
    min_share = float(proportions.min()) if len(proportions) else 0.0
    degenerate = min_share < 0.05
    flag = '  [DEGENERATE <5%]' if degenerate else ''
    prop_str = ', '.join(f'c{i}={p:.3f}' for i, p in enumerate(proportions))
    tag = f' [{stage}]' if stage else ''
    print(f'[qda_kmeans]{tag} k={k} cluster_sizes={counter.most_common()} '
          f'proportions=({prop_str}) min_share={min_share:.3f}{flag}')
    return {
        'counts': counts.tolist(),
        'proportions': proportions.tolist(),
        'min_share': min_share,
        'degenerate': degenerate,
    }

def fit_qda_kmeans(X, class_labels, mode='binary', k_range=None,
                   n_init=20, max_iter=500, random_state=42,
                   temporal_cv_split='2000-01-01', reg_param=0.1):
    """
    Fits a QDA model using the provided class labels, and then applies K-Means
    clustering over the resulting posterior probabilities.

    `reg_param` is forwarded to sklearn's QuadraticDiscriminantAnalysis: it
    shrinks each per-class covariance toward the pooled estimate, stabilizing
    the fit when a class (e.g. recession months) has few samples.
    """
    if mode == 'binary':
        k_range = [2]
    elif mode == 'multiclass':
        k_range = list(k_range) if k_range is not None else [3, 4, 5, 6]
    else:
        raise ValueError(f"mode must be 'binary' or 'multiclass', got {mode!r}")

    # run QDA on the full dataset first to see the best possible (ceiling) performance
    qda = QuadraticDiscriminantAnalysis(store_covariance=True, reg_param=reg_param)
    qda.fit(X.values, class_labels.values)
    
    # Since QDA doesn't give us a clean orthogonal projection like LDA, 
    # we'll use the posterior probabilities as our new feature space.
    Z_qda = qda.predict_proba(X.values)

    col_names = [f'QD_prob_C{i+1}' for i in range(Z_qda.shape[1])]
    Z_df = pd.DataFrame(Z_qda, index=X.index, columns=col_names)

    results = {}
    
    # Try out different values of K to see which gives us the best silhouette score
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=random_state)
        labels = km.fit_predict(Z_qda)
        sil = silhouette_score(Z_qda, labels) if k > 1 else -1
        diagnostics = _cluster_size_diagnostics(labels, k, stage='full')
        results[k] = {
            'model_km': km,
            'model_qda': qda,
            'labels': labels,
            'silhouette': sil,
            'Z_qda': Z_df,
            'mode': mode,
            'cluster_diagnostics': diagnostics,
        }

    # Grab the best variation
    best_k_ceiling = max(results, key=lambda k: results[k]['silhouette'])

    cv_results = None
    
    # If a split date is provided, we do a proper time-series train/test split
    # to make sure we aren't leaking future data into our clustering.
    if temporal_cv_split:
        split_date = pd.Timestamp(temporal_cv_split)
        train_mask = X.index < split_date
        test_mask = X.index >= split_date

        qda_cv = QuadraticDiscriminantAnalysis(store_covariance=True, reg_param=reg_param)
        qda_cv.fit(X.values[train_mask], class_labels.values[train_mask])
        
        Z_train = qda_cv.predict_proba(X.values[train_mask])
        Z_test = qda_cv.predict_proba(X.values[test_mask])

        train_results = {}
        for k in k_range:
            km_k = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter,
                          random_state=random_state)
            train_lab = km_k.fit_predict(Z_train)
            sil_k = silhouette_score(Z_train, train_lab) if k > 1 else -1
            train_diag = _cluster_size_diagnostics(train_lab, k, stage='cv-train')
            train_results[k] = {'km': km_k, 'silhouette': sil_k,
                                'train_labels': train_lab,
                                'cluster_diagnostics': train_diag}

        best_k_cv = max(train_results, key=lambda k: train_results[k]['silhouette'])
        km_cv = train_results[best_k_cv]['km']

        # Now predict regimes on the unseen test data
        labels_test = km_cv.predict(Z_test)
        test_diag = _cluster_size_diagnostics(labels_test, best_k_cv, stage='cv-test')

        cv_results = {
            'best_k_train': best_k_cv,
            'train_silhouette': train_results[best_k_cv]['silhouette'],
            'train_labels': km_cv.labels_,
            'test_labels': labels_test,
            'train_index': X.index[train_mask],
            'test_index': X.index[test_mask],
            'qda_cv': qda_cv,
            'km_cv': km_cv,
            'train_cluster_diagnostics': train_results[best_k_cv]['cluster_diagnostics'],
            'test_cluster_diagnostics': test_diag,
        }

    return results[best_k_ceiling], results, cv_results

def predict_regimes(model_result, X=None):
    labels = model_result['labels']
    Z = model_result['Z_qda']
    return pd.Series(labels, index=Z.index, name='regime')
