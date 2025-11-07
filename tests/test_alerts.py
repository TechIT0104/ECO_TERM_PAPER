from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.alert import fuse_scores


def test_fuse_scores_bounds():
    n = 5
    nlp = pd.Series([0.1, 0.5, 0.9, 0.0, 1.0])
    vendor = pd.Series([0.2, 0.4, 0.6, 0.8, 1.0])
    anom = pd.Series([0.9, 0.1, 0.2, 0.3, 0.4])
    bc = pd.Series([0, 1, 0, 1, 0])
    fused = fuse_scores(nlp, vendor, anom, bc)
    assert len(fused) == n
    assert fused.min() >= 0.0 and fused.max() <= 1.0
