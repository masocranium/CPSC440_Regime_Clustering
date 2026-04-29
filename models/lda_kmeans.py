"""Model 3: LDA + K-Means (Supervised Baseline)"""
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def fit_lda_kmeans(X, class_labels, mode='binary', k_range=None,
                   n_init=20, max_iter=500, random_state=42,
                   temporal_cv_split='2000-01-01'):
    """
    Fisher's LDA using provided class labels, then K-Means in discriminant space.

    Parameters
    ----------
    X : pd.DataFrame
        Preprocessed features (rows = months, cols = features).
    class_labels : pd.Series
        Binary (0/1) if mode='binary', multi-class (>=3 unique values) if 'multiclass'.
    mode : str
        'binary'     -> k fixed at 2 (LDA produces 1 discriminant dim; K-Means with k=2).
        'multiclass' -> k grid-searched over k_range in the (C-1)-dim discriminant space.
    k_range : iterable or None
        Only used in 'multiclass' mode. Defaults to [3, 4, 5, 6] if None.
    temporal_cv_split : str or None
        If provided, runs a rigorous temporal CV: fits LDA *and* selects k using
        only pre-split data, then predicts the post-split. Set to None to skip CV.
    """
    if mode == 'binary':
        k_range = [2]
    elif mode == 'multiclass':
        k_range = list(k_range) if k_range is not None else [3, 4, 5, 6]
    else:
        raise ValueError(f"mode must be 'binary' or 'multiclass', got {mode!r}")

    # -------- Full-sample LDA + K-Means (supervised ceiling) --------
    lda = LinearDiscriminantAnalysis(solver='svd')
    Z_lda = lda.fit_transform(X.values, class_labels.values)

    col_names = [f'LD_{i+1}' for i in range(Z_lda.shape[1])]
    Z_df = pd.DataFrame(Z_lda, index=X.index, columns=col_names)

    results = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=random_state)
        labels = km.fit_predict(Z_lda)
        sil = silhouette_score(Z_lda, labels) if k > 1 else -1
        results[k] = {
            'model_km': km,
            'model_lda': lda,
            'labels': labels,
            'silhouette': sil,
            'Z_lda': Z_df,
            'mode': mode,
        }

    best_k_ceiling = max(results, key=lambda k: results[k]['silhouette'])

    # -------- Rigorous temporal CV: k selected on TRAIN ONLY, important to prevent leakage --------
    cv_results = None
    if temporal_cv_split:
        split_date = pd.Timestamp(temporal_cv_split)
        train_mask = X.index < split_date
        test_mask = X.index >= split_date

        lda_cv = LinearDiscriminantAnalysis(solver='svd')
        Z_train = lda_cv.fit_transform(X.values[train_mask], class_labels.values[train_mask])
        Z_test = lda_cv.transform(X.values[test_mask])

        train_results = {}
        for k in k_range:
            km_k = KMeans(n_clusters=k, n_init=n_init, max_iter=max_iter,
                          random_state=random_state)
            train_lab = km_k.fit_predict(Z_train)
            sil_k = silhouette_score(Z_train, train_lab) if k > 1 else -1
            train_results[k] = {'km': km_k, 'silhouette': sil_k, 'train_labels': train_lab}

        best_k_cv = max(train_results, key=lambda k: train_results[k]['silhouette'])
        km_cv = train_results[best_k_cv]['km']
        labels_test = km_cv.predict(Z_test)

        cv_results = {
            'best_k_train': best_k_cv,
            'train_silhouette': train_results[best_k_cv]['silhouette'],
            'train_labels': km_cv.labels_,
            'test_labels': labels_test,
            'train_index': X.index[train_mask],
            'test_index': X.index[test_mask],
            'lda_cv': lda_cv,
            'km_cv': km_cv,
        }

    return results[best_k_ceiling], results, cv_results


def predict_regimes(model_result, X=None):
    labels = model_result['labels']
    Z = model_result['Z_lda']
    return pd.Series(labels, index=Z.index, name='regime')
