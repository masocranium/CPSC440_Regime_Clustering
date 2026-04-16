import os
import sys
import pandas as pd
import json
import hashlib
import numpy as np
from sqlalchemy import text, create_engine
from sqlalchemy.dialects.mssql import NVARCHAR

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
SERVER = 'MPOLLEYLEGIONPC'
DRIVER = 'ODBC+Driver+17+for+SQL+Server'

def get_connection_string(database='MarketData'):
    return f'mssql+pyodbc://@{SERVER}/{database}?driver={DRIVER}&trusted_connection=yes'

DB_CONNECTION_STR = get_connection_string()

_engines = {}
# ---------------------------------------------------------
# Database Helpers
# ---------------------------------------------------------

def get_db_engine(fast_executemany=False, database='MarketData'):
    return create_engine(get_connection_string(database), fast_executemany=fast_executemany)


def get_engine(database='ML'):
    global _engines
    if database in _engines:
        return _engines[database]
    
    if get_db_engine:
        engine = get_db_engine(database=database)
        _engines[database] = engine
        return engine
    return None

def upsert_data(data, table_name, pk_cols, dtype=None, chunksize=1000, database='ML'):
    """
    Perform an upsert (update or insert) operation.
    data: pandas DataFrame or list of dictionaries
    """
    engine = get_engine(database=database)
    if not engine:
        return

    if isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        df = data

    if df.empty:
        return

    # Sanitize table name for temp table (remove schema dots and brackets)
    safe_table_name = table_name.replace('[', '').replace(']', '').replace('.', '_').lower()
    temp_table_name = f"#temp_{safe_table_name}"
    
    if dtype is None:
        dtype = {}
    
    # Ensure text columns are handled correctly for Master table (example logic preserved)
    if 'ETF_Master' in table_name:
        dtype['Description'] = NVARCHAR(None)
        dtype['FundName'] = NVARCHAR(255)
        dtype['Issuer'] = NVARCHAR(255)
        dtype['Website'] = NVARCHAR(255)

    try:
        with engine.begin() as conn:
            df.to_sql(temp_table_name, conn, if_exists='replace', index=False, dtype=dtype, chunksize=chunksize)
            
            on_clause = " AND ".join([f"target.{col} = source.{col}" for col in pk_cols])
            
            cols = list(df.columns)
            cols_str = ", ".join(cols)
            source_cols_str = ", ".join([f"source.{col}" for col in cols])
            
            update_cols = [col for col in cols if col not in pk_cols]
            if update_cols:
                update_set = ", ".join([f"target.{col} = source.{col}" for col in update_cols])
                update_stmt = f"UPDATE SET {update_set}"
            else:
                update_stmt = f"UPDATE SET target.{pk_cols[0]} = target.{pk_cols[0]}"

            upsert_sql = f"""
            MERGE INTO {table_name} AS target
            USING {temp_table_name} AS source
            ON ({on_clause})
            WHEN MATCHED THEN
                {update_stmt}
            WHEN NOT MATCHED THEN
                INSERT ({cols_str})
                VALUES ({source_cols_str});
            """
            
            conn.execute(text(upsert_sql))
            conn.execute(text(f"DROP TABLE {temp_table_name}"))
            
        # print(f"Successfully upserted {len(df)} records into {table_name}.")
    except Exception as e:
        print(f"Error during upsert: {e}")

def get_or_create_feature_set(features_list, transformations_dict=None, database='ML'):
    """
    Get or create a FeatureSetID based on the list of features and their transformations.
    """
    engine = get_engine(database=database)
    if not engine:
        return None

    if transformations_dict is None:
        transformations_dict = {}

    # Create a canonical string representation for hashing
    # Format: FeatureName:Transformation|FeatureName:Transformation... sorted by FeatureName
    feature_defs = []
    for feat in sorted(features_list):
        trans = transformations_dict.get(feat, 'None')
        feature_defs.append(f"{feat}:{trans}")
    
    canonical_str = "|".join(feature_defs)
    feature_set_hash = hashlib.sha256(canonical_str.encode('utf-8')).hexdigest()

    with engine.connect() as conn:
        # Check if exists
        result = conn.execute(text("SELECT FeatureSetID FROM [ML].[RegimeModeling].FeatureSets WHERE FeatureSetHash = :h"), {"h": feature_set_hash}).fetchone()
        if result:
            return result[0]
        
        # Insert if not exists
        try:
            # Insert FeatureSet
            result = conn.execute(text("INSERT INTO RegimeModeling.FeatureSets (FeatureSetHash) OUTPUT INSERTED.FeatureSetID VALUES (:h)"), {"h": feature_set_hash}).fetchone()
            feature_set_id = result[0]
            conn.commit()

            # Insert FeatureDefinitions
            def_records = []
            for feat in features_list:
                def_records.append({
                    "FeatureSetID": feature_set_id,
                    "FeatureName": feat,
                    "Transformation": transformations_dict.get(feat, 'None')
                })
            
            # Use upsert_data or direct insert for definitions
            # Since we just created the set, we can just insert
            df_defs = pd.DataFrame(def_records)
            df_defs.to_sql('FeatureDefinitions', conn, schema='RegimeModeling', if_exists='append', index=False)
            conn.commit()
            
            return feature_set_id
        except Exception as e:
            print(f"Error creating FeatureSet: {e}")
            conn.rollback()
            # Retry get in case of race condition
            result = conn.execute(text("SELECT FeatureSetID FROM RegimeModeling.FeatureSets WHERE FeatureSetHash = :h"), {"h": feature_set_hash}).fetchone()
            if result:
                return result[0]
            return None

def get_or_create_model_config(model_name, hyperparameters, database='ML'):
    """
    Get or create a ModelConfigID based on model name and hyperparameters dictionary.
    """
    engine = get_engine(database=database)
    if not engine:
        return None

    # Helper for numpy types
    def default_converter(o):
        if isinstance(o, (np.integer, np.int64, np.int32)):
            return int(o)
        if isinstance(o, (np.floating, np.float64, np.float32)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')

    # Canonical JSON for hashing (sorted keys)
    hyperparameters_json = json.dumps(hyperparameters, sort_keys=True, default=default_converter)
    hyperparameters_hash = hashlib.sha256(hyperparameters_json.encode('utf-8')).hexdigest()

    with engine.connect() as conn:
        # Check if exists
        result = conn.execute(text("SELECT ModelConfigID FROM RegimeModeling.ModelConfigs WHERE ModelName = :n AND HyperparametersHash = :h"), {"n": model_name, "h": hyperparameters_hash}).fetchone()
        if result:
            return result[0]
        
        # Insert
        try:
            result = conn.execute(text("""
                INSERT INTO RegimeModeling.ModelConfigs (ModelName, HyperparametersHash, Hyperparameters) 
                OUTPUT INSERTED.ModelConfigID 
                VALUES (:n, :h, :p)
            """), {"n": model_name, "h": hyperparameters_hash, "p": hyperparameters_json}).fetchone()
            conn.commit()
            return result[0]
        except Exception as e:
            print(f"Error creating ModelConfig: {e}")
            conn.rollback()
            # Retry
            result = conn.execute(text("SELECT ModelConfigID FROM RegimeModeling.ModelConfigs WHERE ModelName = :n AND HyperparametersHash = :h"), {"n": model_name, "h": hyperparameters_hash}).fetchone()
            if result:
                return result[0]
            return None

def create_run(model_config_id, feature_set_id, data_start_date=None, data_end_date=None, database='ML'):
    """
    Create a new Run record and return the RunID.
    """
    if data_start_date is None or data_end_date is None:
        print("Data start and end dates must be provided.")
        return None

    engine = get_engine(database=database)
    if not engine:
        return None

    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                INSERT INTO RegimeModeling.Runs (ModelConfigID, FeatureSetID, DataStartDate, DataEndDate)
                OUTPUT INSERTED.RunID
                VALUES (:m, :f, :ds, :de)
            """), {"m": model_config_id, "f": feature_set_id, "ds": data_start_date, "de": data_end_date}).fetchone()
            conn.commit()
            return result[0]
    except Exception as e:
        print(f"Error creating Run: {e}")
        return None

def create_two_stage_run(stage1_run_id, stage2_run_id, data_start_date=None, data_end_date=None, database='ML'):
    """
    Link two runs in the TwoStageRuns table.
    """
    engine = get_engine(database=database)
    if not engine:
        return None

    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                INSERT INTO RegimeModeling.TwoStageRuns (Stage1RunID, Stage2RunID, DataStartDate, DataEndDate)
                OUTPUT INSERTED.TwoStageRunID
                VALUES (:s1, :s2, :ds, :de)
            """), {"s1": stage1_run_id, "s2": stage2_run_id, "ds": data_start_date, "de": data_end_date}).fetchone()
            conn.commit()
            return result[0]
    except Exception as e:
        print(f"Error creating TwoStageRun: {e}")
        return None

def get_run_id(model_config_id, feature_set_id, data_start_date, data_end_date, database='ML'):
    """
    Retrieve an existing RunID if it exists.
    """
    engine = get_engine(database=database)
    if not engine:
        return None
        
    with engine.connect() as conn:
        query = """
            SELECT RunID 
            FROM RegimeModeling.Runs 
            WHERE ModelConfigID = :m 
              AND FeatureSetID = :f 
              AND DataStartDate = :ds 
              AND DataEndDate = :de
        """
        result = conn.execute(text(query), {"m": model_config_id, "f": feature_set_id, "ds": data_start_date, "de": data_end_date}).fetchone()
        if result:
            return result[0]
    return None

def get_gaussian_hmm_result(run_id, database='ML'):
    """
    Retrieve GaussianHMM results for a given RunID.
    Returns a dictionary with model parameters and metrics.
    """
    engine = get_engine(database=database)
    if not engine:
        return None
        
    with engine.connect() as conn:
        query = """
            SELECT LogLikelihood, AIC, BIC, Converged, N_Iter, StartProb, TransMat, Means, Covars
            FROM RegimeModeling.Results_GaussianHMM
            WHERE RunID = :r
        """
        row = conn.execute(text(query), {"r": run_id}).fetchone()
        if row:
            return {
                'LogLikelihood': row[0],
                'AIC': row[1],
                'BIC': row[2],
                'Converged': row[3],
                'N_Iter': row[4],
                'StartProb': json.loads(row[5]) if row[5] else None,
                'TransMat': json.loads(row[6]) if row[6] else None,
                'Means': json.loads(row[7]) if row[7] else None,
                'Covars': json.loads(row[8]) if row[8] else None
            }
    return None

def save_gaussian_hmm_result(run_id, model, bic, aic, log_likelihood, database='ML'):
    """
    Save GaussianHMM results to the database.
    """
    engine = get_engine(database=database)
    if not engine:
        return

    # Helper for numpy serialization
    def default_converter(o):
        if isinstance(o, (np.integer, np.int64, np.int32)):
            return int(o)
        if isinstance(o, (np.floating, np.float64, np.float32)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')

    start_prob_json = json.dumps(model.startprob_, default=default_converter)
    trans_mat_json = json.dumps(model.transmat_, default=default_converter)
    means_json = json.dumps(model.means_, default=default_converter)
    covars_json = json.dumps(model.covars_, default=default_converter)
    
    with engine.connect() as conn:
        # Check if exists to avoid duplicates (though RunID is PK, so insert would fail)
        # We use upsert logic or just insert. Since RunID is 1:1, we can try insert.
        try:
            conn.execute(text("""
                INSERT INTO RegimeModeling.Results_GaussianHMM 
                (RunID, LogLikelihood, AIC, BIC, Converged, N_Iter, StartProb, TransMat, Means, Covars)
                VALUES (:r, :ll, :aic, :bic, :c, :n, :sp, :tm, :m, :cv)
            """), {
                "r": run_id,
                "ll": log_likelihood,
                "aic": aic,
                "bic": bic,
                "c": model.monitor_.converged if hasattr(model, 'monitor_') else True,
                "n": model.monitor_.iter if hasattr(model, 'monitor_') else model.n_iter,
                "sp": start_prob_json,
                "tm": trans_mat_json,
                "m": means_json,
                "cv": covars_json
            })
            conn.commit()
        except Exception as e:
            print(f"Error saving GaussianHMM result: {e}")


