import os
import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Ensure project root is on sys.path for imports
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.ingest import load_and_clean, quick_summary
from src.pipeline.nlp import train_nlp, score_texts, derive_labels
from src.pipeline.anomaly import train_anomaly, score_anomaly, simple_explanations
from src.pipeline.graph import train_vendor_risk, score_vendor, score_vendor_with_model
from src.pipeline.blockchain import enrich_row_with_blockchain, extract_addresses
from src.pipeline.alert import fuse_scores, write_alerts_jsonl, write_alerts_sqlite
from src.pipeline.evaluation import (
    save_nlp_evaluation, save_anomaly_evaluation, save_vendor_evaluation,
    save_snapshot_comparison, save_alerts_table, generate_summary_report, ensure_dir
)
import os
import time
import sqlite3
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

st.set_page_config(page_title="Dark Web Fraud Monitoring", layout="wide")

st.title("Dark Web Marketplaces: AI-Enhanced Monitoring (MVP)")
st.caption("Ingestion, EDA, training, scoring, and explainable alerts.")

with st.sidebar:
    st.header("Data source")
    default_path = os.path.join(os.path.dirname(__file__), "..", "..", "Agora.csv")
    uploaded = st.file_uploader("Upload CSV (Agora-like)", type=["csv"])
    use_default = st.checkbox("Use workspace Agora.csv", value=True)

source = None
if uploaded is not None:
    source = uploaded  # pandas can read from a file-like buffer
elif use_default and os.path.exists(default_path):
    source = os.path.abspath(default_path)
else:
    st.info("Upload a CSV or enable 'Use workspace Agora.csv'.")
    st.stop()

# Clean
with st.spinner("Cleaning and deriving features..."):
    df = load_and_clean(source)

tab1, tab2, tabEval, tab3, tab4, tab5 = st.tabs(["Data", "Train", "Evaluate", "Score & Alerts", "Benchmark (Elliptic)", "About / Docs"])

with tab1:
    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary")
    sum_df = quick_summary(df)
    st.dataframe(sum_df, use_container_width=True, height=300)

    st.subheader("Distributions")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    if "Value" in df.columns:
        sns.kdeplot(df["Value"], ax=ax[0], fill=True)
        ax[0].set_title("USD Value (kde)")
        ax[0].set_xscale("log")
    if "Score" in df.columns:
        sns.kdeplot(df["Score"].dropna(), ax=ax[1], fill=True, color="g")
        ax[1].set_title("Rating Score (kde)")
    st.pyplot(fig, clear_figure=True)

    st.subheader("Top Vendors")
    if "Vendor" in df.columns:
        topv = df["Vendor"].value_counts().head(20)
        st.bar_chart(topv)

with tab2:
    st.subheader("Train models")
    colA, colB, colC = st.columns(3)
    with colA:
        if st.button("Train NLP (TF-IDF + LogisticRegression)"):
            with st.spinner("Training NLP model..."):
                res = train_nlp(df)
            st.success(f"NLP trained. AUC={res['metrics']['auc']:.3f} F1={res['metrics']['f1']:.3f}")
            st.json(res["metrics"])
            st.write("Top tokens:")
            st.table(res["top_tokens"])
    with colB:
        if st.button("Train Numeric Anomaly (IsolationForest)"):
            with st.spinner("Training anomaly detector..."):
                info = train_anomaly(df)
            st.success(f"Anomaly model trained on {info['rows']} rows / {info['n_features']} features")
    with colC:
        if st.button("Train Vendor Risk (node2vec + IF)"):
            with st.spinner("Training vendor risk model..."):
                # Train on a capped subset for speed on Windows
                df_sample = df.sample(min(10000, len(df)), random_state=42)
                info = train_vendor_risk(df_sample)
            st.success(f"Vendor model trained for {info['vendors']} vendors with {info['features']} features")

    st.markdown("---")
    st.subheader("One-click: Train All")
    st.caption("Trains NLP, Anomaly on full data; Vendor risk on a 10k subset for speed.")
    if st.button("Train All"):
        with st.spinner("Training NLP..."):
            res = train_nlp(df)
        st.success(f"NLP trained. AUC={res['metrics']['auc']:.3f} F1={res['metrics']['f1']:.3f}")
        with st.spinner("Training Numeric Anomaly..."):
            infoA = train_anomaly(df)
        st.success(f"Anomaly model trained on {infoA['rows']} rows / {infoA['n_features']} features")
        with st.spinner("Training Vendor Risk (subset 10k)..."):
            df_sample = df.sample(min(10000, len(df)), random_state=42)
            infoG = train_vendor_risk(df_sample)
        st.success(f"Vendor model trained for {infoG['vendors']} vendors with {infoG['features']} features")

with tabEval:
    st.subheader("Evaluate Models")
    st.caption("Assess NLP classification performance with derived labels; inspect anomaly and vendor risk scores; optionally upload labels to compute metrics.")

    # Generate Full Report Button
    st.markdown("### 📊 Generate Full Evaluation Report")
    st.caption("Click below to generate and save all evaluation artifacts: plots, tables, metrics, and a summary report.")
    if st.button("🚀 Generate Full Report", type="primary"):
        with st.spinner("Generating comprehensive evaluation report..."):
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ensure_dir("outputs/figures")
            ensure_dir("outputs/tables")
            
            all_metrics = {}
            
            # NLP
            try:
                y_true = derive_labels(df)
                y_score = score_texts(df.get("text"))
                nlp_metrics = save_nlp_evaluation(df, y_true, y_score, output_dir="outputs", timestamp=timestamp)
                all_metrics["nlp"] = nlp_metrics
                st.success(f"✅ NLP evaluation saved (AUC={nlp_metrics['roc_auc']:.3f})")
            except Exception as e:
                st.warning(f"NLP evaluation skipped: {e}")
            
            # Anomaly
            try:
                anom_s = score_anomaly(df)
                anom_metrics = save_anomaly_evaluation(df, anom_s, output_dir="outputs", timestamp=timestamp)
                all_metrics["anomaly"] = anom_metrics
                st.success(f"✅ Anomaly evaluation saved (mean={anom_metrics['score_mean']:.4f})")
            except Exception as e:
                st.warning(f"Anomaly evaluation skipped: {e}")
            
            # Vendor
            try:
                vend_s = score_vendor(df)
                vend_metrics = save_vendor_evaluation(df, vend_s, output_dir="outputs", timestamp=timestamp)
                all_metrics["vendor"] = vend_metrics
                st.success(f"✅ Vendor evaluation saved ({vend_metrics['n_vendors']} vendors)")
            except Exception as e:
                st.warning(f"Vendor evaluation skipped: {e}")
            
            # Snapshot comparison (if 2+ snapshots exist)
            try:
                import glob
                snaps = sorted(glob.glob(os.path.join("models", "vendor_risk_rows*.joblib")))
                if len(snaps) >= 2:
                    snap_metrics = save_snapshot_comparison(df, snaps[0], snaps[-1], output_dir="outputs", timestamp=timestamp)
                    all_metrics["vendor_snapshot"] = snap_metrics
                    st.success(f"✅ Snapshot comparison saved (Δμ={snap_metrics['delta_mean']:.4f})")
            except Exception as e:
                st.warning(f"Snapshot comparison skipped: {e}")
            
            # Alerts table
            try:
                nlp_s = score_texts(df.get("text"))
                anom_s = score_anomaly(df)
                vend_s = score_vendor(df)
                fused = fuse_scores(pd.Series(nlp_s, index=df.index), vend_s, anom_s)
                expl = simple_explanations(df)
                alerts = df[["Vendor","Item","ItemDescription","Value","cat1","cat2","route"]].copy()
                alerts["nlp_score"] = nlp_s
                alerts["vendor_score"] = vend_s
                alerts["anomaly_score"] = anom_s
                alerts["risk"] = fused
                for c in expl.columns:
                    alerts[c] = expl[c]
                alerts_sorted = alerts.sort_values("risk", ascending=False).reset_index(drop=True)
                save_alerts_table(alerts_sorted, output_dir="outputs", timestamp=timestamp, top_n=100)
                st.success("✅ Top alerts table saved")
            except Exception as e:
                st.warning(f"Alerts table skipped: {e}")
            
            # Elliptic (if present)
            try:
                elliptic_dir = os.path.join(os.path.dirname(__file__), "..", "..", "elliptic_bitcoin_dataset")
                feat_path = os.path.join(elliptic_dir, "elliptic_txs_features.csv")
                class_path = os.path.join(elliptic_dir, "elliptic_txs_classes.csv")
                if os.path.exists(feat_path) and os.path.exists(class_path):
                    with open(os.path.join("outputs", "elliptic_metrics.json"), "r", encoding="utf-8") as f:
                        all_metrics["elliptic"] = json.load(f)
            except Exception:
                pass
            
            # Summary report
            report_path = generate_summary_report(all_metrics, output_dir="outputs", timestamp=timestamp)
            st.success(f"📄 Summary report: {os.path.basename(report_path)}")
            st.balloons()
            st.info("All artifacts saved to `outputs/` folder. Check `outputs/figures/`, `outputs/tables/`, and JSON files.")
    
    st.markdown("---")

    # NLP evaluation with derived labels
    st.markdown("### NLP (listing text risk)")
    try:
        y_true = derive_labels(df)
        y_score = score_texts(df.get("text"))
        from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, confusion_matrix

        auc = roc_auc_score(y_true, y_score)
        # Average precision summarizes PR curve
        from sklearn.metrics import average_precision_score as _ap
        ap = _ap(y_true, y_score)
        st.write({"ROC_AUC": float(auc), "AvgPrecision": float(ap)})

        thr = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
        y_pred = (y_score >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        st.write("Confusion matrix [rows=true 0/1, cols=pred 0/1]:")
        st.write(pd.DataFrame(cm, index=["true_0","true_1"], columns=["pred_0","pred_1"]))

        # Curves
        fpr, tpr, _ = roc_curve(y_true, y_score)
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        figc, axc = plt.subplots(1,2, figsize=(12,4))
        axc[0].plot(fpr, tpr, label=f"AUC={auc:.3f}")
        axc[0].plot([0,1],[0,1],'k--',alpha=0.4)
        axc[0].set_title("ROC Curve"); axc[0].set_xlabel("FPR"); axc[0].set_ylabel("TPR"); axc[0].legend()
        axc[1].plot(rec, prec, label=f"AP={ap:.3f}")
        axc[1].set_title("Precision-Recall Curve"); axc[1].set_xlabel("Recall"); axc[1].set_ylabel("Precision"); axc[1].legend()
        st.pyplot(figc, clear_figure=True)
    except Exception as e:
        st.warning(f"NLP evaluation unavailable: {e}. Train the NLP model first in the Train tab.")

    st.markdown("---")
    # Anomaly evaluation (unsupervised by default)
    st.markdown("### Numeric Anomaly (unsupervised)")
    try:
        anom_s = score_anomaly(df)
        fig_a, ax_a = plt.subplots(figsize=(6,3))
        sns.histplot(anom_s, bins=30, ax=ax_a)
        ax_a.set_title("Anomaly score distribution")
        st.pyplot(fig_a, clear_figure=True)
    except Exception as e:
        st.warning(f"Anomaly scoring unavailable: {e}. Train the anomaly model first in the Train tab.")

    st.caption("Optionally upload listing labels (CSV with columns: Item,label in {0,1}) to compute supervised metrics for anomaly.")
    labels_list_csv = st.file_uploader("Upload listing labels CSV (optional)", type=["csv"], key="labels_list")
    if labels_list_csv is not None:
        try:
            ldf = pd.read_csv(labels_list_csv)
            # simple heuristic: require Item & label columns
            if set(["Item","label"]).issubset(ldf.columns):
                # align by Item exact match
                merged = pd.merge(df[["Item"]].copy(), ldf[["Item","label"]], on="Item", how="left")
                y_sup = merged["label"].astype(float)
                mask = y_sup.isin([0.0,1.0])
                from sklearn.metrics import roc_auc_score, average_precision_score
                auc_a = roc_auc_score(y_sup[mask], anom_s[mask])
                ap_a = average_precision_score(y_sup[mask], anom_s[mask])
                st.success(f"Anomaly supervised metrics on provided labels: ROC-AUC={auc_a:.3f}, AP={ap_a:.3f}, n={int(mask.sum())}")
            else:
                st.warning("Labels CSV must contain columns: Item,label")
        except Exception as e:
            st.warning(f"Failed to evaluate anomaly with labels: {e}")

    st.markdown("---")
    # Vendor evaluation (unsupervised by default)
    st.markdown("### Vendor Risk (unsupervised)")
    try:
        vend_s = score_vendor(df)
        # aggregate to vendor-level (max risk across listings)
        vdf = pd.DataFrame({"Vendor": df["Vendor"].astype(str), "score": vend_s}).groupby("Vendor", as_index=False)["score"].max()
        fig_v, ax_v = plt.subplots(figsize=(6,3))
        sns.histplot(vdf["score"], bins=30, ax=ax_v)
        ax_v.set_title("Vendor risk (max per vendor)")
        st.pyplot(fig_v, clear_figure=True)
        # Snapshot comparison
        st.markdown("#### Snapshot Comparison")
        import glob
        snaps = sorted(glob.glob(os.path.join("models", "vendor_risk_rows*.joblib")))
        if len(snaps) >= 2:
            snap1 = st.selectbox("Baseline snapshot", snaps, index=0)
            snap2 = st.selectbox("Comparison snapshot", snaps, index=len(snaps)-1)
            if snap1 != snap2:
                s1 = score_vendor_with_model(df, snap1)
                s2 = score_vendor_with_model(df, snap2)
                # Aggregate vendor-level max scores
                agg1 = pd.DataFrame({"Vendor": df["Vendor"].astype(str), "score": s1}).groupby("Vendor", as_index=False)["score"].max()
                agg2 = pd.DataFrame({"Vendor": df["Vendor"].astype(str), "score": s2}).groupby("Vendor", as_index=False)["score"].max()
                merged_v = pd.merge(agg1, agg2, on="Vendor", suffixes=("_base","_comp"))
                merged_v["delta"] = merged_v["score_comp"] - merged_v["score_base"]
                st.write("Top delta vendors (comp - base):")
                st.dataframe(merged_v.sort_values("delta", ascending=False).head(15), use_container_width=True)
                # Plot correlation and delta histogram
                fig_snap, ax_snap = plt.subplots(1,2, figsize=(12,4))
                ax_snap[0].scatter(merged_v["score_base"], merged_v["score_comp"], alpha=0.4)
                ax_snap[0].set_xlabel("Baseline score")
                ax_snap[0].set_ylabel("Comparison score")
                ax_snap[0].set_title("Vendor risk snapshot correlation")
                sns.histplot(merged_v["delta"], bins=30, ax=ax_snap[1])
                ax_snap[1].set_title("Delta distribution")
                st.pyplot(fig_snap, clear_figure=True)
                # Save metrics & plots
                os.makedirs("outputs", exist_ok=True)
                summary = {
                    "baseline_snapshot": os.path.basename(snap1),
                    "comparison_snapshot": os.path.basename(snap2),
                    "vendors": int(len(merged_v)),
                    "delta_mean": float(merged_v["delta"].mean()),
                    "delta_std": float(merged_v["delta"].std(ddof=0)),
                    "delta_max": float(merged_v["delta"].max()),
                    "delta_min": float(merged_v["delta"].min()),
                }
                import json
                with open(os.path.join("outputs", "vendor_snapshot_metrics.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f)
                st.success("Snapshot comparison metrics saved to outputs/vendor_snapshot_metrics.json")
        else:
            st.caption("Train vendor model multiple times (different sample sizes) to enable snapshot comparison.")
    except Exception as e:
        st.warning(f"Vendor scoring unavailable: {e}. Train the vendor model first in the Train tab.")

    st.caption("Optionally upload vendor labels (CSV with columns: Vendor,label in {0,1}) to compute supervised metrics.")
    labels_vendor_csv = st.file_uploader("Upload vendor labels CSV (optional)", type=["csv"], key="labels_vendor")
    if labels_vendor_csv is not None:
        try:
            vlab = pd.read_csv(labels_vendor_csv)
            if set(["Vendor","label"]).issubset(vlab.columns):
                vdf = pd.DataFrame({"Vendor": df["Vendor"].astype(str), "score": vend_s}).groupby("Vendor", as_index=False)["score"].max()
                merged_v = pd.merge(vdf, vlab[["Vendor","label"]], on="Vendor", how="left")
                yv = merged_v["label"].astype(float)
                maskv = yv.isin([0.0,1.0])
                from sklearn.metrics import roc_auc_score, average_precision_score
                auc_v = roc_auc_score(yv[maskv], merged_v.loc[maskv, "score"]) 
                ap_v = average_precision_score(yv[maskv], merged_v.loc[maskv, "score"]) 
                st.success(f"Vendor supervised metrics on provided labels: ROC-AUC={auc_v:.3f}, AP={ap_v:.3f}, n={int(maskv.sum())}")
                # Persist evaluation metrics
                os.makedirs("outputs", exist_ok=True)
                import json
                with open(os.path.join("outputs", "vendor_supervised_metrics.json"), "w", encoding="utf-8") as f:
                    json.dump({"roc_auc": float(auc_v), "avg_precision": float(ap_v), "n": int(maskv.sum())}, f)
                st.info("Saved vendor supervised metrics to outputs/vendor_supervised_metrics.json")
            else:
                st.warning("Vendor labels CSV must contain columns: Vendor,label")
        except Exception as e:
            st.warning(f"Failed to evaluate vendor with labels: {e}")

with tab3:
    st.subheader("Score & Generate Alerts")
    use_bc = st.checkbox("Enable blockchain enrichment (uses BlockCypher token)", value=True)
    token_hint = os.getenv("BLOCKCYPHER_TOKEN")
    tok = st.text_input("BlockCypher token (optional here if env is already set)", value=token_hint or "")
    if st.button("Score & Fuse"):
        with st.spinner("Scoring NLP/Anomaly/Vendor and fusing..."):
            nlp_s = score_texts(df.get("text"))
            anom_s = score_anomaly(df)
            vend_s = score_vendor(df)
            if use_bc:
                bc_flags = df.apply(lambda r: 1.0 if len(extract_addresses(str(r.get('Item','')) + ' ' + str(r.get('ItemDescription',''))))>0 else 0.0, axis=1)
            else:
                bc_flags = None
            fused = fuse_scores(pd.Series(nlp_s, index=df.index), vend_s, anom_s, bc_flags)

        # Build alert frame with evidence
        expl = simple_explanations(df)
        alerts = df[["Vendor","Item","ItemDescription","Value","cat1","cat2","route"]].copy()
        alerts["nlp_score"] = nlp_s
        alerts["vendor_score"] = vend_s
        alerts["anomaly_score"] = anom_s
        if bc_flags is not None:
            alerts["bc_flag"] = bc_flags
        alerts["risk"] = fused
        # add simple evidence fields
        for c in expl.columns:
            alerts[c] = expl[c]

        alerts = alerts.sort_values("risk", ascending=False).head(100)
        st.dataframe(alerts.head(25), use_container_width=True)

        # optional enrich a few rows with blockchain info
        if use_bc and len(tok.strip())>0:
            st.caption("Blockchain enrichment for top 5 alerts:")
            sample_ix = alerts.index[:5]
            bc_rows = []
            for i in sample_ix:
                bc_rows.append(enrich_row_with_blockchain(df.loc[i].to_dict(), token=tok))
            st.json(bc_rows)

        # write outputs
        out_json = os.path.join("outputs", "alerts.jsonl")
        out_db = os.path.join("outputs", "alerts.db")
        write_alerts_jsonl(alerts.reset_index(drop=True), out_json)
        write_alerts_sqlite(alerts.reset_index(drop=True), out_db, table="alerts")
        st.success(f"Alerts written to {out_json} and {out_db}")

    st.markdown("---")
    st.subheader("Watch folder (polling UI)")
    st.caption("For true continuous watching use the CLI runner. This UI polls the folder on demand and appends alerts.")
    watch_dir = st.text_input("Folder to watch for CSVs", value=os.path.abspath(os.path.join(os.getcwd(), "stream_in")))
    out_json2 = os.path.join("outputs", "stream_alerts.jsonl")
    out_db2 = os.path.join("outputs", "stream_alerts.db")
    if "watched_files" not in st.session_state:
        st.session_state["watched_files"] = []
    if st.button("Scan now"):
        os.makedirs(watch_dir, exist_ok=True)
        files = [os.path.join(watch_dir, f) for f in os.listdir(watch_dir) if f.lower().endswith('.csv')]
        new_files = [f for f in files if f not in st.session_state["watched_files"]]
        processed_total = 0
        appended_rows = 0
        for fp in new_files:
            try:
                df_new = load_and_clean(fp)
                if len(df_new) == 0:
                    continue
                nlp_s = score_texts(df_new.get("text"))
                anom_s = score_anomaly(df_new)
                vend_s = score_vendor(df_new)
                fused = fuse_scores(pd.Series(nlp_s, index=df_new.index), vend_s, anom_s)
                expl = simple_explanations(df_new)
                alerts_new = df_new[["Vendor","Item","ItemDescription","Value","cat1","cat2","route"]].copy()
                alerts_new["nlp_score"] = nlp_s
                alerts_new["vendor_score"] = vend_s
                alerts_new["anomaly_score"] = anom_s
                alerts_new["risk"] = fused
                for c in expl.columns:
                    alerts_new[c] = expl[c]
                # append outputs
                os.makedirs(os.path.dirname(out_json2), exist_ok=True)
                with open(out_json2, 'a', encoding='utf-8') as f:
                    for _, row in alerts_new.iterrows():
                        f.write(row.to_json() + "\n")
                os.makedirs(os.path.dirname(out_db2), exist_ok=True)
                with sqlite3.connect(out_db2) as con:
                    alerts_new.to_sql("alerts", con, if_exists='append', index=False)
                appended_rows += len(alerts_new)
                processed_total += 1
                st.session_state["watched_files"].append(fp)
            except Exception as e:
                st.warning(f"Failed processing {os.path.basename(fp)}: {e}")
        st.success(f"Processed {processed_total} new file(s), appended {appended_rows} alert row(s)")
    if st.checkbox("Show watched files"):
        st.write([os.path.basename(x) for x in st.session_state["watched_files"]])

with tab4:
    st.subheader("Elliptic Benchmark (illicit vs licit)")
    default_elliptic = os.path.join(os.path.dirname(__file__), "..", "..", "elliptic_bitcoin_dataset")
    elliptic_dir = st.text_input("Elliptic dataset folder", value=os.path.abspath(default_elliptic))
    run_bench = st.button("Run Benchmark")
    if run_bench:
        feat_path = os.path.join(elliptic_dir, "elliptic_txs_features.csv")
        class_path = os.path.join(elliptic_dir, "elliptic_txs_classes.csv")
        if not (os.path.exists(feat_path) and os.path.exists(class_path)):
            st.error("Could not find elliptic_txs_features.csv and elliptic_txs_classes.csv in the folder")
        else:
            import numpy as np
            import pandas as pd
            from sklearn.metrics import roc_auc_score, average_precision_score
            from sklearn.ensemble import IsolationForest
            from sklearn.preprocessing import StandardScaler

            fdf = pd.read_csv(feat_path, header=None)
            # First column is tx id; remaining are features
            txid = fdf.iloc[:,0].astype(str)
            X = fdf.iloc[:,1:]
            cdf = pd.read_csv(class_path)
            cdf.columns = ["txId","class"]
            cdf["txId"] = cdf["txId"].astype(str)
            merged = pd.merge(pd.DataFrame({"txId": txid}), cdf, on="txId", how="left")
            # Map classes: '1' illicit -> 1, '2' licit -> 0; drop unknown '0'
            y = merged["class"].map({'1':1,'2':0})
            mask = y.isin([0,1])
            X = X[mask]
            y = y[mask]

            scaler = StandardScaler()
            Xs = scaler.fit_transform(X.fillna(0.0))
            iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=42)
            iso.fit(Xs)
            # Convert to anomaly probability proxy
            raw = -iso.decision_function(Xs)
            s = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

            auc = roc_auc_score(y, s)
            ap = average_precision_score(y, s)
            st.success(f"Elliptic Benchmark: ROC-AUC={auc:.3f}, Average Precision={ap:.3f} on {len(y)} labeled txs")
            st.caption("Note: Unsupervised anomaly detector on raw features; labels used only for evaluation.")

            # Plots: ROC and PR
            fpr, tpr, _ = roc_curve(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            fig2, ax2 = plt.subplots(1,2, figsize=(12,4))
            ax2[0].plot(fpr, tpr, label=f"AUC={auc:.3f}")
            ax2[0].plot([0,1],[0,1], 'k--', alpha=0.5)
            ax2[0].set_title("ROC Curve")
            ax2[0].set_xlabel("FPR")
            ax2[0].set_ylabel("TPR")
            ax2[0].legend()
            ax2[1].plot(rec, prec, label=f"AP={ap:.3f}")
            ax2[1].set_title("Precision-Recall Curve")
            ax2[1].set_xlabel("Recall")
            ax2[1].set_ylabel("Precision")
            ax2[1].legend()
            st.pyplot(fig2, clear_figure=True)

with tab5:
    st.subheader("How it works")
    st.markdown(
        """
        - Ingestion cleans and normalizes Agora-style listings, parsing BTC→USD Value, extracting categories, and composing a text field.
        - NLP uses TF‑IDF + Logistic Regression to score text risk with explainable top tokens.
        - Graph module builds a Vendor–Item bipartite graph, learns node2vec embeddings, and flags anomalous vendors via IsolationForest.
        - Numeric anomaly runs IsolationForest on price/routes/ratings; we expose z-scores for quick evidence.
        - Optional blockchain enrichment extracts BTC addresses and queries BlockCypher when enabled.
        - Alert fusion blends all scores into a unified risk with human-readable evidence.
        """
    )
    st.subheader("References & prior work")
    st.markdown(
        """
        - Base paper (ACM): [Meiklejohn et al., 2013] <https://dl.acm.org/doi/10.1145/2488388.2488408>
        - VendorLink (entity/vendor linking ideas): <https://github.com/maastrichtlawtech/VendorLink>
        - Darknet market archives: <https://www.gwern.net/DNM-archives>
        """
    )
    st.subheader("Notes & disclaimers")
    st.markdown(
        """
        This tool is for research/educational purposes only. Do not use it to facilitate illegal activities. 
        Blockchain/API lookups may incur rate limiting; set `BLOCKCYPHER_TOKEN` for stable enrichment.
        """
    )
