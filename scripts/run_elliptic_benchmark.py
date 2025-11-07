import os
import sys
import json
import pandas as pd
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def main():
    root = os.getcwd()
    edir = os.path.join(root, 'elliptic_bitcoin_dataset')
    feat_path = os.path.join(edir, 'elliptic_txs_features.csv')
    class_path = os.path.join(edir, 'elliptic_txs_classes.csv')
    if not (os.path.exists(feat_path) and os.path.exists(class_path)):
        print('[elliptic] dataset not found; skipping')
        return

    fdf = pd.read_csv(feat_path, header=None)
    txid = fdf.iloc[:,0].astype(str)
    X = fdf.iloc[:,1:]
    cdf = pd.read_csv(class_path)
    cdf.columns = ['txId','class']
    cdf['txId'] = cdf['txId'].astype(str)
    merged = pd.merge(pd.DataFrame({'txId': txid}), cdf, on='txId', how='left')
    y = merged['class'].map({'1':1,'2':0})
    mask = y.isin([0,1])
    X = X[mask]
    y = y[mask]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.fillna(0.0))
    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=42)
    iso.fit(Xs)
    raw = -iso.decision_function(Xs)
    s = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    auc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    print(f"[elliptic] ROC-AUC={auc:.3f} AP={ap:.3f} n={len(y)}")
    os.makedirs('outputs', exist_ok=True)
    with open(os.path.join('outputs', 'elliptic_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'roc_auc': float(auc), 'avg_precision': float(ap), 'n': int(len(y))}, f)


if __name__ == '__main__':
    main()
