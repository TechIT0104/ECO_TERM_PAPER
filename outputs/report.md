# Dark Web Fraud Monitoring — Training & Evaluation Report

Date: 2025-11-06

## Summary

- Trained NLP, Numeric Anomaly, and Vendor Risk models on `Agora.csv`.
- Scored full dataset; wrote top-100 fused alerts with evidence.
- Ran Elliptic benchmark (unsupervised anomaly) and saved metrics.
- Cloned VendorLink repo for reference under `external/VendorLink`.

## Artifacts

- Models: `models/` (tfidf.joblib, logreg.joblib, anomaly_scaler.joblib, anomaly_iforest.joblib, vendor_risk.joblib)
- Alerts (top-100):
  - JSONL: `outputs/alerts.jsonl`
  - SQLite: `outputs/alerts.db` (table: alerts)
- Elliptic metrics: `outputs/elliptic_metrics.json`

## Key Metrics

- NLP (TF‑IDF + LogisticRegression)
  - Precision: ~0.884
  - Recall: ~0.603
  - F1: ~0.717
  - ROC‑AUC: ~0.989
- Anomaly (IsolationForest)
  - Rows: ~109,598; Features: ~1,099
- Vendor Risk (node2vec + IsolationForest)
  - Vendors trained: ~1,399; Features: 34; sample size: 3,000 listings
- Elliptic benchmark (unsupervised anomaly over features)
  - ROC‑AUC: ~0.101
  - Average Precision: ~0.052
  - Labeled tx: 46,564

Notes: Elliptic numbers reflect a naive unsupervised anomaly on raw features; labels are used only for evaluation and can be improved with feature engineering or semi-supervised methods.

## Next Steps

- Improve Vendor risk coverage by training on a larger sample (e.g., 10k–50k listings) if resources permit.
- Add a few more unit tests (blockchain regex, alert schema round-trip).
- Optional: Integrate select VendorLink heuristics for vendor/entity linking.