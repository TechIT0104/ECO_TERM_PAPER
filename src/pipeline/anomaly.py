from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

NUMERIC_FEATS = ["Value", "Score", "Deals"]
CATEGORICALS = ["route", "cat1", "cat2"]


def _prepare_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Score"] = pd.to_numeric(out.get("Score"), errors="coerce")
    out["Deals"] = pd.to_numeric(out.get("Deals"), errors="coerce")
    return out


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    enc = []
    for col in CATEGORICALS:
        if col in df.columns:
            enc.append(pd.get_dummies(df[col].astype(str), prefix=col, dummy_na=True))
    if enc:
        return pd.concat(enc, axis=1)
    else:
        return pd.DataFrame(index=df.index)


def train_anomaly(df: pd.DataFrame, models_dir: str = "models") -> Dict[str, Any]:
    os.makedirs(models_dir, exist_ok=True)
    base = _prepare_numeric(df)
    X_num = base[NUMERIC_FEATS].copy()
    X_cat = _encode_categoricals(base)
    X = pd.concat([X_num, X_cat], axis=1).fillna(0.0)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    iso.fit(Xs)

    joblib.dump(scaler, os.path.join(models_dir, "anomaly_scaler.joblib"))
    joblib.dump(iso, os.path.join(models_dir, "anomaly_iforest.joblib"))

    # Return basic info
    return {"n_features": int(X.shape[1]), "rows": int(X.shape[0])}


def _load_anomaly(models_dir: str = "models") -> Tuple[StandardScaler, IsolationForest]:
    scaler = joblib.load(os.path.join(models_dir, "anomaly_scaler.joblib"))
    iso = joblib.load(os.path.join(models_dir, "anomaly_iforest.joblib"))
    return scaler, iso


def score_anomaly(df: pd.DataFrame, models_dir: str = "models") -> pd.Series:
    base = _prepare_numeric(df)
    X_num = base[NUMERIC_FEATS].copy()
    X_cat = _encode_categoricals(base)
    X = pd.concat([X_num, X_cat], axis=1).fillna(0.0)
    scaler, iso = _load_anomaly(models_dir)
    Xs = scaler.transform(X)
    # IsolationForest decision_function: higher is less anomalous; invert to get anomaly score in [0,1]
    raw = -iso.decision_function(Xs)
    # Normalize to 0-1
    s = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    return pd.Series(s, index=df.index)


def simple_explanations(df: pd.DataFrame) -> pd.DataFrame:
    # Provide per-feature z-scores for a small set of numeric stats as human-readable evidence
    out = _prepare_numeric(df)
    expl = {}
    for col in NUMERIC_FEATS:
        x = pd.to_numeric(out[col], errors="coerce")
        mu, sd = x.mean(), x.std(ddof=0) + 1e-8
        expl[col + "_z"] = (x - mu) / sd
    return pd.DataFrame(expl)
