import re
from typing import Tuple
import pandas as pd
import numpy as np

AVG_BTC_USD_2014_2015 = 399.0

COL_RENAMES = {
    # normalize common variations (spaces removed later as well)
}


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # strip spaces and unify names to match the historical notebook
    df = df.copy()
    df.columns = [c.replace(" ", "") for c in df.columns]
    return df


def _clean_origin_destination(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["Origin", "Destination"]:
        if col not in df.columns:
            continue
        # Capitalize first letter, drop non-word chars
        df[col] = df[col].astype(str).str.capitalize().str.replace(r"[^\w\s]", "", regex=True)
        # Remove 'only'
        df[col] = df[col].str.replace(r"\bonly\b", "", regex=True).str.strip()
        # Map worldwide/kingdom/us variants
    df.loc[df[col].str.contains(r"world|\bword\b|global", case=False, na=False), col] = "Worldwide"
    df.loc[df[col].str.contains(r"kingdom", case=False, na=False), col] = "Uk"
    # Avoid regex group warnings by dropping parentheses groups
    df.loc[df[col].str.contains(r"\bunited states\b|\bus\b", case=False, na=False), col] = "Usa"
    return df


def _extract_btc_and_value(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Price" not in df.columns:
        return df
    # Remove literal 'BTC'
    btc = df["Price"].astype(str).str.replace("BTC", "", regex=False)
    # Remove obvious junk tokens (any two letters or '/')
    btc = btc[~btc.str.contains(r"[a-zA-Z]{2}|[/]", regex=True, na=False)]
    # Align index back (drop rows that were junk)
    df = df.loc[btc.index].copy()
    # To float
    df["BTC"] = pd.to_numeric(btc, errors="coerce")
    df = df[df["BTC"].notna()].copy()

    # Compute Value in USD with average BTC rate
    df["Value"] = (df["BTC"] * AVG_BTC_USD_2014_2015).round(3)
    df["LogValue"] = np.log(df["Value"]).replace([-np.inf, np.inf], np.nan)

    # Unit mix-up handling
    df = df[df["BTC"] < 4000]  # drop nonsensical outliers
    df.loc[df["BTC"] > 1000, "Value"] = df.loc[df["BTC"] > 1000, "BTC"]
    return df


def _expand_rating_and_deals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Rating" in df.columns:
        df["Score"] = df["Rating"].astype(str).str.split("/").str[0]
        df["Deals"] = np.nan
        mask_deal = df["Score"].str.contains(r"deal", case=False, na=False)
        df.loc[mask_deal, "Deals"] = df.loc[mask_deal, "Score"].str.extract(r"(\d+)")
        df.loc[mask_deal, "Score"] = np.nan
        # remove tildes and other stray chars then convert
        df["Score"] = df["Score"].str.replace(r"[~]", "", regex=True)
        df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    return df


def _expand_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Category" in df.columns:
        cats = df["Category"].astype(str).str.split("/", expand=True)
        for i in range(cats.shape[1]):
            df[f"cat{i+1}"] = cats[i]
    return df


def _compose_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    item_col = "Item" if "Item" in df.columns else None
    desc_col = "ItemDescription" if "ItemDescription" in df.columns else ("Item Description" if "Item Description" in df.columns else None)
    parts = []
    if item_col:
        parts.append(df[item_col].astype(str))
    if desc_col:
        parts.append(df[desc_col].astype(str))
    if parts:
        df["text"] = (parts[0] if len(parts) == 1 else (parts[0] + " " + parts[1])).str.strip()
    return df


def load_and_clean(csv_path: str, encoding: str = "latin1") -> pd.DataFrame:
    """
    Load Agora-like CSV, normalize and derive features ready for modeling.
    Returns a cleaned DataFrame with columns: BTC, Value, LogValue, Score, Deals, cat1..cat4, Origin, Destination, text.
    """
    df = pd.read_csv(csv_path, encoding=encoding)
    df = _standardize_columns(df)
    # Ensure Item is string for safe ops
    if "Item" in df.columns:
        df["Item"] = df["Item"].astype(str)
    # Clean fields
    df = _clean_origin_destination(df)
    df = _extract_btc_and_value(df)
    df = _expand_rating_and_deals(df)
    df = _expand_categories(df)
    df = _compose_text(df)

    # Derive a simple route feature
    if "Origin" in df.columns and "Destination" in df.columns:
        df["route"] = (df["Origin"].fillna("?") + "->" + df["Destination"].fillna("?"))

    return df


def quick_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact summary similar to the old notebook custom_describe."""
    rows = []
    for col in df.columns:
        try:
            mode_val = df[col].mode().iloc[0]
            mode_cnt = (df[col] == mode_val).sum()
        except Exception:
            mode_val, mode_cnt = None, None
        rows.append({
            "Column": col,
            "Unique": df[col].nunique(dropna=True),
            "Missing": df[col].isna().sum(),
            "Mode": mode_val,
            "ModeOccurence": mode_cnt,
            "dtype": str(df[col].dtype),
        })
    return pd.DataFrame(rows).set_index("Column")
