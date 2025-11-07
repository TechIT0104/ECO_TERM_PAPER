import os
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure repo root on sys.path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.ingest import load_and_clean
from src.pipeline.nlp import train_nlp, score_texts
from src.pipeline.anomaly import train_anomaly, score_anomaly
from src.pipeline.graph import train_vendor_risk, score_vendor


SAMPLE_CSV = ROOT / "data" / "samples" / "sample_agora.csv"


def test_load_and_clean_smoke():
    assert SAMPLE_CSV.exists(), f"Sample CSV missing at {SAMPLE_CSV}"
    df = load_and_clean(str(SAMPLE_CSV))
    assert len(df) > 0
    # key derived columns
    for col in ["BTC", "Value", "LogValue", "cat1", "text", "route"]:
        assert col in df.columns, f"Missing column: {col}"
    # values look reasonable
    assert (df["Value"] > 0).all()
    assert df["text"].astype(str).str.len().gt(0).any()


def test_train_and_score_nlp(tmp_path):
    df = load_and_clean(str(SAMPLE_CSV))
    models_dir = tmp_path / "models"
    res = train_nlp(df, models_dir=str(models_dir))
    assert (models_dir / "tfidf.joblib").exists()
    assert (models_dir / "logreg.joblib").exists()
    scores = score_texts(df.get("text"), models_dir=str(models_dir))
    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(df)
    assert np.isfinite(scores).all()


def test_train_and_score_anomaly(tmp_path):
    df = load_and_clean(str(SAMPLE_CSV))
    models_dir = tmp_path / "models"
    info = train_anomaly(df, models_dir=str(models_dir))
    assert info["n_features"] > 0
    s = score_anomaly(df, models_dir=str(models_dir))
    assert len(s) == len(df)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_train_and_score_vendor(tmp_path):
    df = load_and_clean(str(SAMPLE_CSV))
    models_dir = tmp_path / "models"
    info = train_vendor_risk(df, models_dir=str(models_dir))
    assert info["vendors"] >= 1
    sv = score_vendor(df, models_dir=str(models_dir))
    assert len(sv) == len(df)
    assert sv.min() >= 0.0 and sv.max() <= 1.0
