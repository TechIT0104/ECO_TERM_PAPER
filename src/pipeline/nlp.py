from dataclasses import dataclass
from typing import Tuple, Dict, Any
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support

RISKY_CATS1 = {"Weapons", "Data", "Services", "Counterfeit"}
RISKY_CATS2 = {"Hacking", "Lethal firearms", "Fraud", "Carding", "Documents"}

@dataclass
class NLPModelArtifacts:
    vectorizer_path: str
    model_path: str


def derive_labels(df: pd.DataFrame) -> pd.Series:
    # Heuristic: risk=1 if category belongs to known risky categories
    c1 = df.get("cat1", pd.Series(index=df.index, dtype=object)).fillna("")
    c2 = df.get("cat2", pd.Series(index=df.index, dtype=object)).fillna("")
    risk = (c1.isin(RISKY_CATS1) | c2.isin(RISKY_CATS2))
    return risk.astype(int)


def train_nlp(df: pd.DataFrame, models_dir: str = "models") -> Dict[str, Any]:
    os.makedirs(models_dir, exist_ok=True)
    labels = derive_labels(df)
    text = df.get("text", pd.Series(index=df.index, dtype=str)).fillna("")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(text, labels, test_size=0.2, random_state=42, stratify=labels)

    vec = TfidfVectorizer(max_features=30000, ngram_range=(1,2), min_df=2)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = LogisticRegression(max_iter=300, n_jobs=None)
    clf.fit(Xtr, y_train)

    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)[:,1]
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_test, proba)

    # Save artifacts
    vpath = os.path.join(models_dir, "tfidf.joblib")
    mpath = os.path.join(models_dir, "logreg.joblib")
    joblib.dump(vec, vpath)
    joblib.dump(clf, mpath)

    # Top tokens explanation by weights
    feature_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_idx = np.argsort(coefs)[-20:][::-1]
    top_tokens = list(zip(feature_names[top_idx].tolist(), coefs[top_idx].round(4).tolist()))

    return {
        "artifacts": NLPModelArtifacts(vectorizer_path=vpath, model_path=mpath),
        "metrics": {"precision": float(prec), "recall": float(rec), "f1": float(f1), "auc": float(auc)},
        "top_tokens": top_tokens,
        "test_size": int(Xte.shape[0])
    }


def load_nlp(models_dir: str = "models") -> Tuple[TfidfVectorizer, LogisticRegression]:
    vec = joblib.load(os.path.join(models_dir, "tfidf.joblib"))
    clf = joblib.load(os.path.join(models_dir, "logreg.joblib"))
    return vec, clf


def score_texts(texts: pd.Series, models_dir: str = "models") -> np.ndarray:
    vec, clf = load_nlp(models_dir)
    X = vec.transform(texts.fillna(""))
    return clf.predict_proba(X)[:,1]
