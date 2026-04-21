#!/usr/bin/env python
"""
Generate a CSV summary table of the latest model runs.
Run from project root:
    python examples/all_models/generate_summary_table.py
"""
import os
import sys
import sqlite3
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(project_root, 'results', 'runs.db')

def export_summary_to_csv(output_filename="model_summary.csv"):
    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}")
        return

    conn = sqlite3.connect(db_path)
    
    # Query to get the latest run for each model
    query = """
    WITH LatestRuns AS (
        SELECT MAX(r.run_id) as run_id, mc.model_name
        FROM runs r
        JOIN model_configs mc ON r.model_config_id = mc.model_config_id
        GROUP BY mc.model_name
    )
    SELECT lr.model_name, lr.run_id, re.metric_name, re.metric_value
    FROM LatestRuns lr
    JOIN results_evaluation re ON lr.run_id = re.run_id
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()

    if df.empty:
        print("No evaluation data found in the database.")
        return

    # Pivot the table so metrics become columns
    summary_df = df.pivot(index=['model_name', 'run_id'], columns='metric_name', values='metric_value').reset_index()
    
    # Save to CSV
    out_path = os.path.join(project_root, 'results', output_filename)
    summary_df.to_csv(out_path, index=False)
    print(f"Summary table successfully generated and saved to: {out_path}")

if __name__ == "__main__":
    export_summary_to_csv()