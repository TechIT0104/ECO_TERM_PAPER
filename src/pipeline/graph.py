from typing import Dict, Any
import os
import networkx as nx
import pandas as pd
import numpy as np
from node2vec import Node2Vec
from sklearn.ensemble import IsolationForest
import joblib


def build_vendor_item_graph(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    # Bipartite: vendors (type='vendor') and items (type='item')
    for idx, row in df.iterrows():
        vendor = str(row.get('Vendor', 'unknown_vendor'))
        item_id = f"item_{idx}"
        G.add_node(vendor, nodetype='vendor')
        G.add_node(item_id, nodetype='item', value=row.get('Value'), cat1=row.get('cat1'))
        G.add_edge(vendor, item_id)
    return G


def train_vendor_risk(df: pd.DataFrame, models_dir: str = "models", snapshot: bool = True) -> Dict[str, Any]:
    os.makedirs(models_dir, exist_ok=True)
    G = build_vendor_item_graph(df)
    # Node2Vec on whole graph; we'll keep vendor embeddings only
    n2v = Node2Vec(G, dimensions=32, walk_length=10, num_walks=50, workers=1, quiet=True)
    model = n2v.fit(window=5, min_count=1, batch_words=64)

    vendors = [n for n, d in G.nodes(data=True) if d.get('nodetype') == 'vendor']
    X_emb = []
    for v in vendors:
        X_emb.append(model.wv[v] if v in model.wv else np.zeros(32))
    X_emb = np.vstack(X_emb) if len(X_emb) else np.zeros((0, 32))

    # Add simple centrality features
    deg = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G, k=min(500, max(1, G.number_of_nodes() // 10)), seed=42)
    X_cent = np.array([[deg.get(v, 0.0), btw.get(v, 0.0)] for v in vendors]) if vendors else np.zeros((0, 2))

    X = np.hstack([X_emb, X_cent]) if len(X_emb) else X_cent
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    if X.shape[0] > 0:
        iso.fit(X)
    obj = {
        "vendors": vendors,
        "iso": iso,
        "dims": X.shape[1],
        "deg": deg,
        "btw": btw,
        "model": model,
        "meta": {"trained_rows": int(len(df)), "vendors": int(len(vendors))},
    }
    main_path = os.path.join(models_dir, "vendor_risk.joblib")
    joblib.dump(obj, main_path)
    # Also save a snapshot keyed by rows used for training (listing sample size)
    if snapshot:
        snap_path = os.path.join(models_dir, f"vendor_risk_rows{len(df)}.joblib")
        try:
            joblib.dump(obj, snap_path)
        except Exception:
            pass

    return {"vendors": len(vendors), "features": int(X.shape[1]) if X.size else 0}


def score_vendor(df: pd.DataFrame, models_dir: str = "models") -> pd.Series:
    obj = joblib.load(os.path.join(models_dir, "vendor_risk.joblib"))
    vendors, iso, model, deg, btw = obj["vendors"], obj["iso"], obj["model"], obj["deg"], obj["btw"]

    uniq = df["Vendor"].astype(str).fillna("unknown_vendor").unique().tolist()
    X_emb = []
    for v in uniq:
        vec = obj["model"].wv[v] if v in obj["model"].wv else np.zeros(obj["dims"] - 2)
        X_emb.append(vec)
    X_emb = np.vstack(X_emb) if len(X_emb) else np.zeros((0, obj["dims"] - 2))
    X_cent = np.array([[deg.get(v, 0.0), btw.get(v, 0.0)] for v in uniq]) if uniq else np.zeros((0, 2))
    X = np.hstack([X_emb, X_cent]) if len(X_emb) else X_cent

    if X.shape[0] == 0:
        return pd.Series(0.0, index=df.index)

    raw = -iso.decision_function(X)
    s = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    # Map back to rows by vendor
    m = {v: s[i] for i, v in enumerate(uniq)}
    return df["Vendor"].astype(str).map(m).fillna(0.0)


def score_vendor_with_model(df: pd.DataFrame, model_path: str) -> pd.Series:
    """Score vendor risk using a specific saved model snapshot."""
    obj = joblib.load(model_path)
    iso, model, deg, btw = obj["iso"], obj["model"], obj["deg"], obj["btw"]
    dims = obj.get("dims", 34)
    uniq = df["Vendor"].astype(str).fillna("unknown_vendor").unique().tolist()
    X_emb = []
    for v in uniq:
        vec = model.wv[v] if v in model.wv else np.zeros(dims - 2)
        X_emb.append(vec)
    X_emb = np.vstack(X_emb) if len(X_emb) else np.zeros((0, dims - 2))
    X_cent = np.array([[deg.get(v, 0.0), btw.get(v, 0.0)] for v in uniq]) if uniq else np.zeros((0, 2))
    X = np.hstack([X_emb, X_cent]) if len(X_emb) else X_cent
    if X.shape[0] == 0:
        return pd.Series(0.0, index=df.index)
    raw = -iso.decision_function(X)
    s = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    m = {v: s[i] for i, v in enumerate(uniq)}
    return df["Vendor"].astype(str).map(m).fillna(0.0)
