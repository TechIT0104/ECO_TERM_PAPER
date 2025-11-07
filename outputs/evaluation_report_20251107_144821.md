# Model Evaluation Report
Generated: 2025-11-07 14:49:09

## NLP Model (Text Risk Classification)

- **ROC-AUC**: 0.993400781239496
- **Average Precision**: 0.9020172147084027
- **Precision**: 0.9147609147609148
- **Recall**: 0.6500461680517082
- **F1-Score**: 0.7600129547662744
- **Samples**: 109598 (5415 positive)

## Anomaly Detection (Numeric Features)

- **Samples**: 109598
- **Score Mean**: 0.2823
- **Score Std**: 0.1687
- **Score Range**: [0.0000, 1.0000]

## Vendor Risk Model (Graph + Node2Vec)

- **Vendors**: 3189
- **Score Mean**: 0.2578
- **Score Std**: 0.1742
- **Score Range**: [0.0000, 1.0000]

## Vendor Model Snapshot Comparison

- **Baseline**: vendor_risk_rows10000.joblib
- **Comparison**: vendor_risk_rows25000.joblib
- **Vendors**: 3189
- **Correlation**: 0.789
- **Delta Mean**: 0.0415
- **Delta Std**: 0.1072
- **Delta Range**: [-0.3322, 0.6179]

## Outputs

- Figures: `outputs/figures/` (nlp/, anomaly/, vendor/)
- Tables: `outputs/tables/` (top_alerts, top_vendors, snapshot_deltas)
- Metrics: `outputs/*.json` (nlp_metrics, anomaly_metrics, vendor_metrics, etc.)
- Alerts: `outputs/alerts.jsonl`, `outputs/alerts.db`
