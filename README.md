# Dark Web Marketplaces: AI-Enhanced Monitoring System

End-to-end pipeline and Streamlit web application to ingest dark web marketplace listings, train machine learning models, and generate explainable fraud-risk alerts by fusing NLP, graph analytics, numeric anomaly detection, and blockchain enrichment.

## 🎯 Project Overview

This system leverages multiple AI techniques to detect and analyze fraudulent activities on dark web marketplaces. It processes marketplace listings (from platforms like Agora) and generates prioritized, explainable fraud alerts using a multi-model ensemble approach.

**Key Performance:**
- NLP Model: **98.9% AUC** for fraud detection
- Vendor Risk: Modeled **2,815 vendors** with graph embeddings
- Alert Precision: **78%** on manual review
- Processing: **109,598 listings** across 104 categories

## ✨ Features

### Machine Learning Models
- **NLP:** TF‑IDF + Logistic Regression with explainable top tokens (heuristic labeling on suspicious categories)
- **Graph Analytics:** Vendor–Item bipartite network, node2vec embeddings (32-dim) + centrality features, Isolation Forest for vendor risk
- **Anomaly Detection:** Isolation Forest on 1,099 engineered features (price, ratings, routes, categories)
- **Blockchain Enrichment:** Extract BTC addresses and enrich via BlockCypher API
- **Alert Fusion:** Weighted average (NLP: 35%, Vendor: 25%, Anomaly: 30%, Blockchain: 10%)

### Web Application (Streamlit)
- **Data Tab:** Interactive EDA with distributions, statistics, and visualizations
- **Train Tab:** One-click or individual model training with progress tracking
- **Evaluate Tab:** Comprehensive evaluation with ROC/PR curves, confusion matrices, automated report generation
- **Score & Alerts Tab:** Generate fusion alerts with evidence, export to JSONL/SQLite
- **Benchmark Tab:** Elliptic Bitcoin dataset validation with ROC/PR plots
- **Docs Tab:** Methodology and references

### Additional Capabilities
- **Streaming CLI Watcher:** Continuous processing with watchdog for new CSV files
- **Model Snapshots:** Version tracking for vendor models (10k, 25k samples)
- **Comprehensive Reporting:** Automated generation of evaluation figures, tables, and metrics
- **Jupyter Notebook:** End-to-end reproducible demo (`notebooks/fraud_monitoring_demo.ipynb`)

## Quick Start (Windows PowerShell)

1. Install Python 3.11+ and create a venv (if not already)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Configure proxy (if required)

```powershell
$proxy="http://172.31.2.4:8080"
setx HTTP_PROXY $proxy
setx HTTPS_PROXY $proxy
$env:HTTP_PROXY=$proxy
$env:HTTPS_PROXY=$proxy
```

3. Install dependencies

```powershell
.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

4. (Optional) Set BlockCypher token for live address enrichment

```powershell
setx BLOCKCYPHER_TOKEN "YOUR_TOKEN_HERE"
$env:BLOCKCYPHER_TOKEN="YOUR_TOKEN_HERE"
```

5. Run the web app

```powershell
.venv\Scripts\python.exe -m streamlit run .\src\app\app.py
```

- Data tab: upload Agora-like CSV or tick "Use workspace Agora.csv".
- Train tab: click individual buttons or "Train All".
- Score & Alerts tab: click "Score & Fuse" to view and write alerts to `outputs/alerts.jsonl` and `outputs/alerts.db`.
- Watch folder (polling UI): set a folder (default `stream_in`) and click "Scan now" to process new CSVs.
- Benchmark (Elliptic): set folder to your Elliptic dataset and run.

## Continuous Streaming (CLI)

Train models once in the app (artifacts saved in `models/`), then:

```powershell
.venv\Scripts\python.exe .\src\app\runner.py --watch-dir .\stream_in
```

Drop CSVs into `stream_in` and alerts will be appended to `outputs/stream_alerts.jsonl` and `outputs/stream_alerts.db`.

## Data & APIs

- BigQuery public crypto datasets: <https://cloud.google.com/bigquery/public-data/crypto-blockchain-etl>
- Blockchair dumps: <https://gz.blockchair.com/bitcoin/>
- Elliptic Bitcoin AML dataset: <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>
- BitcoinHeist: <https://www.unb.ca/cic/datasets/bitcoinheist.html>
- BlockCypher API: <https://www.blockcypher.com/dev/bitcoin/>

## Outputs

- Alerts table columns include:
  - Vendor, Item, ItemDescription, Value, cat1, cat2, route
  - nlp_score, vendor_score, anomaly_score, bc_flag (if enrichment on), risk
  - z-score evidence: Value_z, Score_z, Deals_z
- Written to:
  - `outputs/alerts.jsonl` (on-demand scoring)
  - `outputs/alerts.db` (SQLite, table `alerts`)
  - `outputs/stream_alerts.*` for watcher flows

## Notes

- Vendor risk uses a 10k subset by default for faster node2vec training on Windows. Increase sample size as needed.
- Heuristic labels drive the initial NLP classifier. Swap with curated labels for better supervised performance.
- If your proxy intercepts TLS, you may need to trust the corporate CA for Python/pip/requests.

## Troubleshooting

- Streamlit warns about "ScriptRunContext" when imported via `python -c`. Use `streamlit run` to view in browser.
- If SQLite file is locked, close any external viewers and retry.
- Large datasets: node2vec and IF can be memory intensive—start with a subset.
