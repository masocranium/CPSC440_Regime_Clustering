-- SQLite schema for regime modeling experiment tracking
-- Auto-applied by DBUtils.init_db()

CREATE TABLE IF NOT EXISTS feature_sets (
    feature_set_id INTEGER PRIMARY KEY AUTOINCREMENT,
    feature_set_hash TEXT NOT NULL UNIQUE,
    created_date TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feature_definitions (
    feature_definition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    feature_set_id INTEGER NOT NULL,
    feature_name TEXT NOT NULL,
    transformation TEXT,
    FOREIGN KEY (feature_set_id) REFERENCES feature_sets (feature_set_id)
);

CREATE TABLE IF NOT EXISTS model_configs (
    model_config_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    hyperparameters_hash TEXT NOT NULL,
    hyperparameters TEXT,
    created_date TEXT DEFAULT (datetime('now')),
    UNIQUE (model_name, hyperparameters_hash)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_config_id INTEGER NOT NULL,
    feature_set_id INTEGER NOT NULL,
    run_date TEXT DEFAULT (datetime('now')),
    data_start_date TEXT,
    data_end_date TEXT,
    git_commit_hash TEXT,
    FOREIGN KEY (model_config_id) REFERENCES model_configs (model_config_id),
    FOREIGN KEY (feature_set_id) REFERENCES feature_sets (feature_set_id)
);

CREATE TABLE IF NOT EXISTS two_stage_runs (
    two_stage_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    stage1_run_id INTEGER NOT NULL,
    stage2_run_id INTEGER NOT NULL,
    data_start_date TEXT,
    data_end_date TEXT,
    FOREIGN KEY (stage1_run_id) REFERENCES runs (run_id),
    FOREIGN KEY (stage2_run_id) REFERENCES runs (run_id)
);

-- `k` = number of regimes/clusters/states for this run. Canonical across all
-- results_* tables so viz can filter uniformly via WHERE k = ?.
CREATE TABLE IF NOT EXISTS results_kmeans (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    inertia REAL,
    silhouette_score REAL,
    centroids TEXT,
    converged INTEGER,
    n_iter INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_gmm (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    log_likelihood REAL,
    bic REAL,
    aic REAL,
    covariance_type TEXT,
    n_components INTEGER,
    converged INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_lda (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    mode TEXT,
    n_discriminants INTEGER,
    silhouette_score REAL,
    best_k INTEGER,
    cv_best_k_train INTEGER,
    cv_train_silhouette REAL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_qda (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    mode TEXT,
    n_features INTEGER,
    silhouette_score REAL,
    best_k INTEGER,
    cv_best_k_train INTEGER,
    cv_train_silhouette REAL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_gaussian_hmm (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    log_likelihood REAL,
    aic REAL,
    bic REAL,
    converged INTEGER,
    n_iter INTEGER,
    start_prob TEXT,
    trans_mat TEXT,
    means TEXT,
    covars TEXT,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_mixture_vae (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    final_elbo REAL,
    reconstruction_loss REAL,
    kl_divergence REAL,
    temporal_loss REAL,
    latent_dim INTEGER,
    n_clusters INTEGER,
    n_epochs INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_spectral_hmm (
    run_id INTEGER PRIMARY KEY,
    k INTEGER,
    n_clusters INTEGER,
    silhouette_score REAL,
    eigenvalues TEXT,
    eigengaps TEXT,
    startprob TEXT,
    trans_mat TEXT,
    means TEXT,
    covars TEXT,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS results_evaluation (
    evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    metric_layer TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    metric_extra TEXT,
    created_date TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES runs (run_id),
    UNIQUE (run_id, metric_layer, metric_name)
);

CREATE INDEX IF NOT EXISTS idx_results_evaluation_run
    ON results_evaluation (run_id, metric_layer);

CREATE TABLE IF NOT EXISTS regime_sequences (
    sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    predicted_regime INTEGER NOT NULL,
    regime_probability TEXT,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE INDEX IF NOT EXISTS idx_regime_sequences_run_date
    ON regime_sequences (run_id, date);

CREATE TABLE IF NOT EXISTS results_qda (
    run_id INTEGER PRIMARY KEY,
    mode TEXT,
    n_features INTEGER,
    silhouette_score REAL,
    best_k INTEGER,
    cv_best_k_train INTEGER,
    cv_train_silhouette REAL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);
