import os
import json
import hashlib
import sqlite3
import datetime
import numpy as np
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'runs.db')


def _default_converter(o):
    if isinstance(o, (np.integer, np.int64, np.int32)):
        return int(o)
    if isinstance(o, (np.floating, np.float64, np.float32)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (datetime.date, datetime.datetime, pd.Timestamp)):
        return o.isoformat()
    raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')


def get_connection(db_path=None):
    path = db_path or DB_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return sqlite3.connect(path)


_RESULTS_TABLES_WITH_K = (
    'results_kmeans', 'results_gmm', 'results_lda', 'results_qda',
    'results_gaussian_hmm', 'results_mixture_vae', 'results_spectral_hmm',
)


def _migrate_add_k_columns(conn):
    """Add `k INTEGER` to each results_* table on pre-existing DBs.

    SQLite has no `ADD COLUMN IF NOT EXISTS`; we inspect PRAGMA and skip if
    the column already exists. Safe to run every init.
    """
    for table in _RESULTS_TABLES_WITH_K:
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if 'k' not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN k INTEGER")


def init_db(db_path=None):
    schema_path = os.path.join(os.path.dirname(__file__), 'CREATE', 'models', 'models.sql')
    with open(schema_path) as f:
        schema_sql = f.read()
    conn = get_connection(db_path)
    conn.executescript(schema_sql)
    _migrate_add_k_columns(conn)
    conn.commit()
    conn.close()


# ---- Feature Sets ----

def get_or_create_feature_set(features_list, transformations_dict=None, db_path=None):
    if transformations_dict is None:
        transformations_dict = {}

    feature_defs = []
    for feat in sorted(features_list):
        trans = transformations_dict.get(feat, 'None')
        feature_defs.append(f"{feat}:{trans}")

    canonical_str = "|".join(feature_defs)
    feature_set_hash = hashlib.sha256(canonical_str.encode('utf-8')).hexdigest()

    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute("SELECT feature_set_id FROM feature_sets WHERE feature_set_hash = ?",
                (feature_set_hash,))
    row = cur.fetchone()
    if row:
        conn.close()
        return row[0]

    cur.execute("INSERT INTO feature_sets (feature_set_hash) VALUES (?)",
                (feature_set_hash,))
    feature_set_id = cur.lastrowid

    for feat in features_list:
        trans = transformations_dict.get(feat, 'None')
        cur.execute(
            "INSERT INTO feature_definitions (feature_set_id, feature_name, transformation) VALUES (?, ?, ?)",
            (feature_set_id, feat, trans))

    conn.commit()
    conn.close()
    return feature_set_id


# ---- Model Configs ----

def get_or_create_model_config(model_name, hyperparameters, db_path=None):
    hyperparameters_json = json.dumps(hyperparameters, sort_keys=True, default=_default_converter)
    hyperparameters_hash = hashlib.sha256(hyperparameters_json.encode('utf-8')).hexdigest()

    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        "SELECT model_config_id FROM model_configs WHERE model_name = ? AND hyperparameters_hash = ?",
        (model_name, hyperparameters_hash))
    row = cur.fetchone()
    if row:
        conn.close()
        return row[0]

    cur.execute(
        "INSERT INTO model_configs (model_name, hyperparameters_hash, hyperparameters) VALUES (?, ?, ?)",
        (model_name, hyperparameters_hash, hyperparameters_json))
    model_config_id = cur.lastrowid
    conn.commit()
    conn.close()
    return model_config_id


# ---- Runs ----

def create_run(model_config_id, feature_set_id, data_start_date=None, data_end_date=None, db_path=None):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO runs (model_config_id, feature_set_id, data_start_date, data_end_date) VALUES (?, ?, ?, ?)",
        (model_config_id, feature_set_id, str(data_start_date), str(data_end_date)))
    run_id = cur.lastrowid
    conn.commit()
    conn.close()
    return run_id


def get_run_id(model_config_id, feature_set_id, data_start_date, data_end_date, db_path=None):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT run_id FROM runs WHERE model_config_id = ? AND feature_set_id = ? AND data_start_date = ? AND data_end_date = ?",
        (model_config_id, feature_set_id, str(data_start_date), str(data_end_date)))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None


def create_two_stage_run(stage1_run_id, stage2_run_id, data_start_date=None, data_end_date=None, db_path=None):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO two_stage_runs (stage1_run_id, stage2_run_id, data_start_date, data_end_date) VALUES (?, ?, ?, ?)",
        (stage1_run_id, stage2_run_id, str(data_start_date), str(data_end_date)))
    two_stage_run_id = cur.lastrowid
    conn.commit()
    conn.close()
    return two_stage_run_id


# ---- Results: KMeans ----

def save_kmeans_result(run_id, inertia, silhouette_score, centroids, converged=True, n_iter=None, k=None, db_path=None):
    centroids_json = json.dumps(centroids, default=_default_converter) if centroids is not None else None
    conn = get_connection(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO results_kmeans (run_id, k, inertia, silhouette_score, centroids, converged, n_iter) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (run_id, int(k) if k is not None else None,
         float(inertia) if inertia else None, float(silhouette_score), centroids_json,
         1 if converged else 0, n_iter))
    conn.commit()
    conn.close()


# ---- Results: GMM ----

def save_gmm_result(run_id, log_likelihood, bic, aic, covariance_type, n_components, converged=True, k=None, db_path=None):
    conn = get_connection(db_path)
    # `k` mirrors n_components; kept separate so viz can filter uniformly.
    k_val = int(k) if k is not None else int(n_components)
    conn.execute(
        "INSERT OR REPLACE INTO results_gmm (run_id, k, log_likelihood, bic, aic, covariance_type, n_components, converged) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, k_val, float(log_likelihood), float(bic), float(aic), covariance_type, int(n_components),
         1 if converged else 0))
    conn.commit()
    conn.close()


# ---- Results: LDA ----

def save_lda_result(run_id, mode, n_discriminants, silhouette_score, best_k,
                    cv_best_k_train=None, cv_train_silhouette=None, k=None, db_path=None):
    conn = get_connection(db_path)
    # `k` mirrors best_k for canonical cross-model filtering.
    k_val = int(k) if k is not None else int(best_k)
    conn.execute(
        "INSERT OR REPLACE INTO results_lda (run_id, k, mode, n_discriminants, silhouette_score, best_k, cv_best_k_train, cv_train_silhouette) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, k_val, mode, int(n_discriminants), float(silhouette_score), int(best_k),
         int(cv_best_k_train) if cv_best_k_train is not None else None,
         float(cv_train_silhouette) if cv_train_silhouette is not None else None))
    conn.commit()
    conn.close()


# ---- Results: Gaussian HMM ----

def save_gaussian_hmm_result(run_id, model, bic, aic, log_likelihood, k=None, db_path=None):
    start_prob_json = json.dumps(model.startprob_, default=_default_converter)
    trans_mat_json = json.dumps(model.transmat_, default=_default_converter)
    means_json = json.dumps(model.means_, default=_default_converter)
    covars_json = json.dumps(model.covars_, default=_default_converter)
    converged = model.monitor_.converged if hasattr(model, 'monitor_') else True
    n_iter = model.monitor_.iter if hasattr(model, 'monitor_') else model.n_iter
    k_val = int(k) if k is not None else int(model.n_components)

    conn = get_connection(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO results_gaussian_hmm (run_id, k, log_likelihood, aic, bic, converged, n_iter, start_prob, trans_mat, means, covars) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, k_val, float(log_likelihood), float(aic), float(bic), 1 if converged else 0, int(n_iter),
         start_prob_json, trans_mat_json, means_json, covars_json))
    conn.commit()
    conn.close()


def get_gaussian_hmm_result(run_id, db_path=None):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT log_likelihood, aic, bic, converged, n_iter, start_prob, trans_mat, means, covars FROM results_gaussian_hmm WHERE run_id = ?",
        (run_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return {
            'log_likelihood': row[0], 'aic': row[1], 'bic': row[2],
            'converged': bool(row[3]), 'n_iter': row[4],
            'start_prob': json.loads(row[5]) if row[5] else None,
            'trans_mat': json.loads(row[6]) if row[6] else None,
            'means': json.loads(row[7]) if row[7] else None,
            'covars': json.loads(row[8]) if row[8] else None,
        }
    return None


# ---- Results: Mixture VAE ----

def save_mixture_vae_result(run_id, final_elbo, reconstruction_loss, kl_divergence,
                            temporal_loss=None, latent_dim=None, n_clusters=None,
                            n_epochs=None, k=None, db_path=None):
    conn = get_connection(db_path)
    k_val = int(k) if k is not None else (int(n_clusters) if n_clusters else None)
    conn.execute(
        "INSERT OR REPLACE INTO results_mixture_vae (run_id, k, final_elbo, reconstruction_loss, kl_divergence, temporal_loss, latent_dim, n_clusters, n_epochs) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, k_val, float(final_elbo), float(reconstruction_loss), float(kl_divergence),
         float(temporal_loss) if temporal_loss is not None else None,
         int(latent_dim) if latent_dim else None,
         int(n_clusters) if n_clusters else None,
         int(n_epochs) if n_epochs else None))
    conn.commit()
    conn.close()


# ---- Results: Spectral HMM ----

def save_spectral_hmm_result(run_id, n_clusters, silhouette_score, eigenvalues,
                             eigengaps, startprob, trans_mat, means, covars,
                             k=None, db_path=None):
    conn = get_connection(db_path)
    k_val = int(k) if k is not None else int(n_clusters)
    conn.execute(
        "INSERT OR REPLACE INTO results_spectral_hmm (run_id, k, n_clusters, silhouette_score, eigenvalues, eigengaps, startprob, trans_mat, means, covars) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, k_val, int(n_clusters), float(silhouette_score),
         json.dumps(eigenvalues, default=_default_converter),
         json.dumps(eigengaps, default=_default_converter),
         json.dumps(startprob, default=_default_converter),
         json.dumps(trans_mat, default=_default_converter),
         json.dumps(means, default=_default_converter),
         json.dumps(covars, default=_default_converter)))
    conn.commit()
    conn.close()


def get_spectral_hmm_result(run_id, db_path=None):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT n_clusters, silhouette_score, eigenvalues, eigengaps, startprob, trans_mat, means, covars FROM results_spectral_hmm WHERE run_id = ?",
        (run_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return {
            'n_clusters': row[0], 'silhouette_score': row[1],
            'eigenvalues': json.loads(row[2]) if row[2] else None,
            'eigengaps': json.loads(row[3]) if row[3] else None,
            'startprob': json.loads(row[4]) if row[4] else None,
            'trans_mat': json.loads(row[5]) if row[5] else None,
            'means': json.loads(row[6]) if row[6] else None,
            'covars': json.loads(row[7]) if row[7] else None,
        }
    return None


# ---- Results: Evaluation Metrics (universal) ----

def save_evaluation_metric(run_id, layer, name, value, extra=None, db_path=None):
    extra_json = json.dumps(extra, default=_default_converter) if extra is not None else None
    conn = get_connection(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO results_evaluation (run_id, metric_layer, metric_name, metric_value, metric_extra) VALUES (?, ?, ?, ?, ?)",
        (run_id, layer, name, float(value) if value is not None else None, extra_json))
    conn.commit()
    conn.close()


def save_evaluation_metrics(run_id, metrics, db_path=None):
    """Bulk-insert a dict of {(layer, name): (value, extra)}."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    rows = []
    for (layer, name), payload in metrics.items():
        if isinstance(payload, tuple):
            value, extra = payload
        else:
            value, extra = payload, None
        extra_json = json.dumps(extra, default=_default_converter) if extra is not None else None
        rows.append((run_id, layer, name,
                     float(value) if value is not None else None, extra_json))
    cur.executemany(
        "INSERT OR REPLACE INTO results_evaluation (run_id, metric_layer, metric_name, metric_value, metric_extra) VALUES (?, ?, ?, ?, ?)",
        rows)
    conn.commit()
    conn.close()


def get_evaluation_metrics(run_id, db_path=None):
    conn = get_connection(db_path)
    df = pd.read_sql_query(
        "SELECT metric_layer, metric_name, metric_value, metric_extra FROM results_evaluation WHERE run_id = ? ORDER BY metric_layer, metric_name",
        conn, params=(run_id,))
    conn.close()
    return df


def get_run_metadata(run_id, db_path=None):
    """Join runs + model_configs + feature_sets for one run."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """SELECT r.run_id, r.model_config_id, r.feature_set_id, r.run_date,
                  r.data_start_date, r.data_end_date,
                  mc.model_name, mc.hyperparameters_hash, mc.hyperparameters,
                  fs.feature_set_hash
           FROM runs r
           JOIN model_configs mc ON r.model_config_id = mc.model_config_id
           JOIN feature_sets fs ON r.feature_set_id = fs.feature_set_id
           WHERE r.run_id = ?""",
        (run_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return {
        'run_id': row[0], 'model_config_id': row[1], 'feature_set_id': row[2],
        'run_date': row[3], 'data_start_date': row[4], 'data_end_date': row[5],
        'model_name': row[6], 'hyperparameters_hash': row[7],
        'hyperparameters': json.loads(row[8]) if row[8] else {},
        'feature_set_hash': row[9],
    }


def list_runs(db_path=None):
    conn = get_connection(db_path)
    df = pd.read_sql_query(
        """SELECT r.run_id, mc.model_name, r.run_date, r.data_start_date, r.data_end_date,
                  fs.feature_set_hash
           FROM runs r
           JOIN model_configs mc ON r.model_config_id = mc.model_config_id
           JOIN feature_sets fs ON r.feature_set_id = fs.feature_set_id
           ORDER BY r.run_id""", conn)
    conn.close()
    return df


# ---- Regime Sequences (universal) ----

def save_regime_sequences(run_id, dates, labels, probabilities=None, db_path=None):
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute("DELETE FROM regime_sequences WHERE run_id = ?", (run_id,))

    rows = []
    for i, (date, label) in enumerate(zip(dates, labels)):
        prob_json = None
        if probabilities is not None:
            prob_json = json.dumps(probabilities[i].tolist() if hasattr(probabilities[i], 'tolist')
                                  else list(probabilities[i]), default=_default_converter)
        rows.append((run_id, str(date), int(label), prob_json))

    cur.executemany(
        "INSERT INTO regime_sequences (run_id, date, predicted_regime, regime_probability) VALUES (?, ?, ?, ?)",
        rows)
    conn.commit()
    conn.close()


def get_regime_sequences(run_id, db_path=None):
    conn = get_connection(db_path)
    df = pd.read_sql_query(
        "SELECT date, predicted_regime, regime_probability FROM regime_sequences WHERE run_id = ? ORDER BY date",
        conn, params=(run_id,))
    conn.close()
    return df

# ---- Results: QDA ----

def save_qda_result(run_id, mode, n_features, silhouette_score, best_k,
                    cv_best_k_train=None, cv_train_silhouette=None, k=None, db_path=None):
    conn = get_connection(db_path)
    k_val = int(k) if k is not None else int(best_k)
    conn.execute(
        "INSERT OR REPLACE INTO results_qda (run_id, k, mode, n_features, silhouette_score, best_k, cv_best_k_train, cv_train_silhouette) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, k_val, mode, int(n_features), float(silhouette_score), int(best_k),
         int(cv_best_k_train) if cv_best_k_train is not None else None,
         float(cv_train_silhouette) if cv_train_silhouette is not None else None))
    conn.commit()
    conn.close()
