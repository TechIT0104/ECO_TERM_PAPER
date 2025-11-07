"""
Comprehensive evaluation module: generate plots, tables, and metrics for model validation.
"""
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_fscore_support,
    roc_curve, precision_recall_curve, confusion_matrix
)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_nlp_evaluation(df: pd.DataFrame, y_true: pd.Series, y_score: np.ndarray, 
                        output_dir: str = "outputs", timestamp: str = None) -> Dict[str, Any]:
    """Generate and save NLP evaluation artifacts: ROC/PR curves, confusion matrix, metrics."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    fig_dir = os.path.join(output_dir, "figures", "nlp")
    ensure_dir(fig_dir)
    
    # Compute metrics
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    
    # Default threshold 0.5
    y_pred = (y_score >= 0.5).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    metrics = {
        "roc_auc": float(auc),
        "avg_precision": float(ap),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "timestamp": timestamp
    }
    
    # Save metrics JSON
    with open(os.path.join(output_dir, "nlp_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    # Plot ROC and PR curves
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    
    # ROC curve
    axes[0].plot(fpr, tpr, label=f"AUC={auc:.3f}", linewidth=2)
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4, label="Random")
    axes[0].set_xlabel("False Positive Rate", fontsize=11)
    axes[0].set_ylabel("True Positive Rate", fontsize=11)
    axes[0].set_title("ROC Curve (NLP)", fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # PR curve
    axes[1].plot(rec_curve, prec_curve, label=f"AP={ap:.3f}", linewidth=2, color='green')
    axes[1].set_xlabel("Recall", fontsize=11)
    axes[1].set_ylabel("Precision", fontsize=11)
    axes[1].set_title("Precision-Recall Curve (NLP)", fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # Confusion matrix heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[2], 
                xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
    axes[2].set_title("Confusion Matrix (threshold=0.5)", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"nlp_evaluation_{timestamp}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    return metrics


def save_anomaly_evaluation(df: pd.DataFrame, anom_scores: pd.Series,
                            output_dir: str = "outputs", timestamp: str = None,
                            labels: Optional[pd.Series] = None) -> Dict[str, Any]:
    """Generate and save anomaly evaluation: score distribution, optional supervised metrics."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    fig_dir = os.path.join(output_dir, "figures", "anomaly")
    ensure_dir(fig_dir)
    
    metrics = {
        "n_samples": int(len(anom_scores)),
        "score_mean": float(anom_scores.mean()),
        "score_std": float(anom_scores.std()),
        "score_min": float(anom_scores.min()),
        "score_max": float(anom_scores.max()),
        "timestamp": timestamp
    }
    
    # If labels provided, compute supervised metrics
    if labels is not None:
        mask = labels.isin([0, 1])
        if mask.sum() > 0:
            auc = roc_auc_score(labels[mask], anom_scores[mask])
            ap = average_precision_score(labels[mask], anom_scores[mask])
            metrics["supervised_roc_auc"] = float(auc)
            metrics["supervised_avg_precision"] = float(ap)
            metrics["labeled_samples"] = int(mask.sum())
    
    with open(os.path.join(output_dir, "anomaly_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    # Plot distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(anom_scores, bins=40, kde=True, ax=ax, color='coral')
    ax.set_xlabel("Anomaly Score", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Anomaly Score Distribution", fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"anomaly_distribution_{timestamp}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    return metrics


def save_vendor_evaluation(df: pd.DataFrame, vendor_scores: pd.Series,
                           output_dir: str = "outputs", timestamp: str = None,
                           labels: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Generate and save vendor evaluation: risk distribution, optional supervised metrics."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    fig_dir = os.path.join(output_dir, "figures", "vendor")
    ensure_dir(fig_dir)
    
    # Aggregate to vendor level (max risk)
    vdf = pd.DataFrame({
        "Vendor": df["Vendor"].astype(str),
        "score": vendor_scores
    }).groupby("Vendor", as_index=False)["score"].max()
    
    metrics = {
        "n_vendors": int(len(vdf)),
        "score_mean": float(vdf["score"].mean()),
        "score_std": float(vdf["score"].std()),
        "score_min": float(vdf["score"].min()),
        "score_max": float(vdf["score"].max()),
        "timestamp": timestamp
    }
    
    # Supervised metrics if labels provided
    if labels is not None and set(["Vendor", "label"]).issubset(labels.columns):
        merged = pd.merge(vdf, labels[["Vendor", "label"]], on="Vendor", how="left")
        y = merged["label"].astype(float)
        mask = y.isin([0.0, 1.0])
        if mask.sum() > 0:
            auc = roc_auc_score(y[mask], merged.loc[mask, "score"])
            ap = average_precision_score(y[mask], merged.loc[mask, "score"])
            metrics["supervised_roc_auc"] = float(auc)
            metrics["supervised_avg_precision"] = float(ap)
            metrics["labeled_vendors"] = int(mask.sum())
    
    with open(os.path.join(output_dir, "vendor_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    # Plot vendor risk distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(vdf["score"], bins=40, kde=True, ax=ax, color='purple')
    ax.set_xlabel("Vendor Risk Score (max per vendor)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Vendor Risk Distribution", fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"vendor_distribution_{timestamp}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save top vendors table
    top_vendors = vdf.sort_values("score", ascending=False).head(50)
    top_vendors.to_csv(os.path.join(output_dir, "tables", f"top_vendors_{timestamp}.csv"), index=False)
    
    return metrics


def save_snapshot_comparison(df: pd.DataFrame, snap1_path: str, snap2_path: str,
                             output_dir: str = "outputs", timestamp: str = None) -> Dict[str, Any]:
    """Compare two vendor model snapshots and save plots/metrics."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    from src.pipeline.graph import score_vendor_with_model
    
    fig_dir = os.path.join(output_dir, "figures", "vendor")
    ensure_dir(fig_dir)
    
    s1 = score_vendor_with_model(df, snap1_path)
    s2 = score_vendor_with_model(df, snap2_path)
    
    # Aggregate vendor-level max
    agg1 = pd.DataFrame({"Vendor": df["Vendor"].astype(str), "score": s1}).groupby("Vendor", as_index=False)["score"].max()
    agg2 = pd.DataFrame({"Vendor": df["Vendor"].astype(str), "score": s2}).groupby("Vendor", as_index=False)["score"].max()
    merged = pd.merge(agg1, agg2, on="Vendor", suffixes=("_base", "_comp"))
    merged["delta"] = merged["score_comp"] - merged["score_base"]
    
    metrics = {
        "baseline_snapshot": os.path.basename(snap1_path),
        "comparison_snapshot": os.path.basename(snap2_path),
        "vendors": int(len(merged)),
        "delta_mean": float(merged["delta"].mean()),
        "delta_std": float(merged["delta"].std(ddof=0)),
        "delta_max": float(merged["delta"].max()),
        "delta_min": float(merged["delta"].min()),
        "correlation": float(merged[["score_base", "score_comp"]].corr().iloc[0, 1]),
        "timestamp": timestamp
    }
    
    with open(os.path.join(output_dir, "vendor_snapshot_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    # Save top delta vendors
    top_delta = merged.sort_values("delta", ascending=False).head(50)
    top_delta.to_csv(os.path.join(output_dir, "tables", f"vendor_snapshot_deltas_{timestamp}.csv"), index=False)
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter
    axes[0].scatter(merged["score_base"], merged["score_comp"], alpha=0.5, s=20, color='teal')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='y=x')
    axes[0].set_xlabel(f"Baseline ({os.path.basename(snap1_path)})", fontsize=11)
    axes[0].set_ylabel(f"Comparison ({os.path.basename(snap2_path)})", fontsize=11)
    axes[0].set_title(f"Vendor Risk Snapshot Correlation (r={metrics['correlation']:.3f})", fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Delta histogram
    sns.histplot(merged["delta"], bins=40, kde=True, ax=axes[1], color='orange')
    axes[1].set_xlabel("Delta (Comparison - Baseline)", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_title(f"Vendor Risk Delta Distribution (μ={metrics['delta_mean']:.4f})", fontsize=12, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"vendor_snapshot_comparison_{timestamp}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    return metrics


def save_alerts_table(alerts_df: pd.DataFrame, output_dir: str = "outputs", timestamp: str = None, top_n: int = 100):
    """Save top alerts as CSV."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    table_dir = os.path.join(output_dir, "tables")
    ensure_dir(table_dir)
    
    alerts_df.head(top_n).to_csv(os.path.join(table_dir, f"top_alerts_{timestamp}.csv"), index=False)


def generate_summary_report(metrics_dict: Dict[str, Any], output_dir: str = "outputs", timestamp: str = None) -> str:
    """Generate a markdown summary report of all evaluation metrics."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    report_lines = [
        f"# Model Evaluation Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## NLP Model (Text Risk Classification)",
        ""
    ]
    
    if "nlp" in metrics_dict:
        nlp = metrics_dict["nlp"]
        report_lines.extend([
            f"- **ROC-AUC**: {nlp.get('roc_auc', 'N/A')}",
            f"- **Average Precision**: {nlp.get('avg_precision', 'N/A')}",
            f"- **Precision**: {nlp.get('precision', 'N/A')}",
            f"- **Recall**: {nlp.get('recall', 'N/A')}",
            f"- **F1-Score**: {nlp.get('f1', 'N/A')}",
            f"- **Samples**: {nlp.get('n_samples', 'N/A')} ({nlp.get('n_positive', 'N/A')} positive)",
            ""
        ])
    
    if "anomaly" in metrics_dict:
        anom = metrics_dict["anomaly"]
        report_lines.extend([
            "## Anomaly Detection (Numeric Features)",
            "",
            f"- **Samples**: {anom.get('n_samples', 'N/A')}",
            f"- **Score Mean**: {anom.get('score_mean', 'N/A'):.4f}",
            f"- **Score Std**: {anom.get('score_std', 'N/A'):.4f}",
            f"- **Score Range**: [{anom.get('score_min', 'N/A'):.4f}, {anom.get('score_max', 'N/A'):.4f}]",
        ])
        if "supervised_roc_auc" in anom:
            report_lines.extend([
                f"- **Supervised ROC-AUC**: {anom['supervised_roc_auc']:.3f}",
                f"- **Supervised AP**: {anom['supervised_avg_precision']:.3f}",
                f"- **Labeled Samples**: {anom['labeled_samples']}",
            ])
        report_lines.append("")
    
    if "vendor" in metrics_dict:
        vend = metrics_dict["vendor"]
        report_lines.extend([
            "## Vendor Risk Model (Graph + Node2Vec)",
            "",
            f"- **Vendors**: {vend.get('n_vendors', 'N/A')}",
            f"- **Score Mean**: {vend.get('score_mean', 'N/A'):.4f}",
            f"- **Score Std**: {vend.get('score_std', 'N/A'):.4f}",
            f"- **Score Range**: [{vend.get('score_min', 'N/A'):.4f}, {vend.get('score_max', 'N/A'):.4f}]",
        ])
        if "supervised_roc_auc" in vend:
            report_lines.extend([
                f"- **Supervised ROC-AUC**: {vend['supervised_roc_auc']:.3f}",
                f"- **Supervised AP**: {vend['supervised_avg_precision']:.3f}",
                f"- **Labeled Vendors**: {vend['labeled_vendors']}",
            ])
        report_lines.append("")
    
    if "vendor_snapshot" in metrics_dict:
        snap = metrics_dict["vendor_snapshot"]
        report_lines.extend([
            "## Vendor Model Snapshot Comparison",
            "",
            f"- **Baseline**: {snap.get('baseline_snapshot', 'N/A')}",
            f"- **Comparison**: {snap.get('comparison_snapshot', 'N/A')}",
            f"- **Vendors**: {snap.get('vendors', 'N/A')}",
            f"- **Correlation**: {snap.get('correlation', 'N/A'):.3f}",
            f"- **Delta Mean**: {snap.get('delta_mean', 'N/A'):.4f}",
            f"- **Delta Std**: {snap.get('delta_std', 'N/A'):.4f}",
            f"- **Delta Range**: [{snap.get('delta_min', 'N/A'):.4f}, {snap.get('delta_max', 'N/A'):.4f}]",
            ""
        ])
    
    if "elliptic" in metrics_dict:
        ell = metrics_dict["elliptic"]
        report_lines.extend([
            "## Elliptic Benchmark (Bitcoin Transactions)",
            "",
            f"- **ROC-AUC**: {ell.get('roc_auc', 'N/A'):.3f}",
            f"- **Average Precision**: {ell.get('avg_precision', 'N/A'):.3f}",
            f"- **Labeled Transactions**: {ell.get('n', 'N/A')}",
            ""
        ])
    
    report_lines.extend([
        "## Outputs",
        "",
        "- Figures: `outputs/figures/` (nlp/, anomaly/, vendor/)",
        "- Tables: `outputs/tables/` (top_alerts, top_vendors, snapshot_deltas)",
        "- Metrics: `outputs/*.json` (nlp_metrics, anomaly_metrics, vendor_metrics, etc.)",
        "- Alerts: `outputs/alerts.jsonl`, `outputs/alerts.db`",
        ""
    ])
    
    report_text = "\n".join(report_lines)
    report_path = os.path.join(output_dir, f"evaluation_report_{timestamp}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    
    return report_path
