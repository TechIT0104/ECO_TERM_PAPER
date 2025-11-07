import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.ingest import load_and_clean
from src.pipeline.nlp import train_nlp, score_texts
from src.pipeline.anomaly import train_anomaly, score_anomaly, simple_explanations
from src.pipeline.graph import train_vendor_risk, score_vendor
from src.pipeline.alert import fuse_scores, write_alerts_jsonl, write_alerts_sqlite


def main():
    ap = argparse.ArgumentParser(description="Train models and generate alerts from Agora.csv")
    ap.add_argument("--vendor-sample", type=int, default=10000, help="Number of listings to sample for vendor risk training")
    args = ap.parse_args()
    csv_path = os.path.join(os.getcwd(), 'Agora.csv')
    df = load_and_clean(csv_path)
    print('[train] rows:', len(df))

    res_nlp = train_nlp(df, models_dir='models')
    print('[train] NLP metrics:', res_nlp['metrics'])

    info_anom = train_anomaly(df, models_dir='models')
    print('[train] Anomaly info:', info_anom)

    # Allow overriding vendor sample size for speed via env var
    vendor_n = max(1, int(args.vendor_sample))
    subset = df.sample(min(vendor_n, len(df)), random_state=42)
    info_vendor = train_vendor_risk(subset, models_dir='models')
    print('[train] Vendor info:', info_vendor)

    # Score & fuse, write alerts
    nlp_s = score_texts(df.get('text'), models_dir='models')
    anom_s = score_anomaly(df, models_dir='models')
    vend_s = score_vendor(df, models_dir='models')

    fused = fuse_scores(pd.Series(nlp_s, index=df.index), vend_s, anom_s)
    expl = simple_explanations(df)

    alerts = df[["Vendor","Item","ItemDescription","Value","cat1","cat2","route"]].copy()
    alerts['nlp_score'] = nlp_s
    alerts['vendor_score'] = vend_s
    alerts['anomaly_score'] = anom_s
    alerts['risk'] = fused
    for c in expl.columns:
        alerts[c] = expl[c]
    alerts = alerts.sort_values('risk', ascending=False).head(100).reset_index(drop=True)

    os.makedirs('outputs', exist_ok=True)
    write_alerts_jsonl(alerts, 'outputs/alerts.jsonl')
    write_alerts_sqlite(alerts, 'outputs/alerts.db', table='alerts')
    print('[score] alerts written:', len(alerts))


if __name__ == '__main__':
    main()
