from typing import Dict, Any
import os
import json
import sqlite3
import pandas as pd


def fuse_scores(nlp_score: pd.Series, vendor_score: pd.Series, anomaly_score: pd.Series, bc_flags: pd.Series | None = None) -> pd.Series:
    s1 = (nlp_score.fillna(0.0)).clip(0,1)
    s2 = (vendor_score.fillna(0.0)).clip(0,1)
    s3 = (anomaly_score.fillna(0.0)).clip(0,1)
    s4 = (bc_flags.fillna(0.0)) if bc_flags is not None else 0.0
    # Simple weighted average; can be calibrated later
    w = [0.35, 0.25, 0.30, 0.10]
    fused = (w[0]*s1) + (w[1]*s2) + (w[2]*s3) + (w[3]*s4)
    return fused.clip(0,1)


def write_alerts_jsonl(df_alerts: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for _, row in df_alerts.iterrows():
            f.write(json.dumps(row, default=lambda o: o if isinstance(o, (int,float,str,bool,list,dict)) else str(o)) + "\n")


def write_alerts_sqlite(df_alerts: pd.DataFrame, sqlite_path: str = "outputs/alerts.db", table: str = "alerts"):
    os.makedirs(os.path.dirname(sqlite_path), exist_ok=True)
    with sqlite3.connect(sqlite_path) as con:
        df_alerts.to_sql(table, con, if_exists='replace', index=False)
