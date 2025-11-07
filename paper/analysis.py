"""analysis.py
Reads Agora.csv and produces summary statistics, LaTeX tables, and a histogram saved to paper/figures.
Run: python analysis.py
"""
import re
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SRC = os.path.join(os.path.dirname(__file__), '..', 'Agora.csv')
OUT_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(OUT_DIR, 'figures')
if not os.path.exists(FIG_DIR):
    os.makedirs(FIG_DIR)

# Helper to extract numeric price from strings like '0.05 BTC' or '4564.0 BTC'
def parse_price(x):
    if pd.isna(x):
        return np.nan
    s = str(x)
    # find first float-looking pattern
    m = re.search(r"([0-9]+\.?[0-9]*([eE][-+]?[0-9]+)?)", s)
    if m:
        try:
            return float(m.group(1))
        except:
            return np.nan
    return np.nan

# Load CSV with robust encoding handling
csv_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'Agora.csv'))
df = None
for enc in (None, 'utf-8', 'latin-1'):
    try:
        if enc is None:
            df = pd.read_csv(csv_path)
        else:
            df = pd.read_csv(csv_path, encoding=enc)
        break
    except Exception:
        df = None
        continue
if df is None:
    # final attempt with replacement to avoid fatal decode errors
    df = pd.read_csv(csv_path, encoding='latin-1', errors='replace')

# Normalize column names (strip whitespace)
df.columns = df.columns.str.strip()

# Basic cleaning
df['price_btc'] = df['Price'].apply(parse_price)
df['Category'] = df['Category'].fillna('Unknown')

# Descriptive stats
summary = {}
summary['n_listings'] = len(df)
summary['n_vendors'] = df['Vendor'].nunique()
summary['n_categories'] = df['Category'].nunique()
summary['price_mean'] = df['price_btc'].mean()
summary['price_median'] = df['price_btc'].median()
summary['price_std'] = df['price_btc'].std()
summary['price_min'] = df['price_btc'].min()
summary['price_max'] = df['price_btc'].max()

# Top categories and vendors
top_cats = df['Category'].value_counts().head(10)
top_vendors = df['Vendor'].value_counts().head(10)

# Save a LaTeX fragment with tables
tex_out = os.path.join(OUT_DIR, 'generated_tables.tex')
with open(tex_out, 'w', encoding='utf-8') as f:
    f.write('% Auto-generated tables from analysis.py\n')
    f.write('\\section{Descriptive statistics}\n')
    f.write('\\begin{table}[ht]\n\\centering\n')
    f.write('\\caption{Dataset summary statistics}\\label{tab:summary}\\n')
    f.write('\\begin{tabular}{lr}\\toprule\\n')
    for k,v in summary.items():
        f.write(f"{k.replace('_',' ') } & {v} \\\\ \n")
    f.write('\\bottomrule\\n\\end{tabular}\\n\\end{table}\\n\n')

    f.write('\\section{Top categories and vendors}\\n')
    # categories
    f.write('\\begin{table}[ht]\n\\centering\\caption{Top categories by listing count}\\n')
    f.write('\\begin{tabular}{lr}\\toprule\\nCategory & Count \\\\ \\n')
    for cat, cnt in top_cats.items():
        f.write(f"{cat} & {cnt} \\\\ \n")
    f.write('\\bottomrule\\n\\end{tabular}\\n\\end{table}\\n')

    # vendors
    f.write('\\begin{table}[ht]\n\\centering\\caption{Top vendors by listing count}\\n')
    f.write('\\begin{tabular}{lr}\\toprule\\nVendor & Count \\\\ \\n')
    for vname, cnt in top_vendors.items():
        vname_clean = str(vname).replace('&','\\&')
        f.write(f"{vname_clean} & {cnt} \\\\ \n")
    f.write('\\bottomrule\\n\\end{tabular}\\n\\end{table}\\n')

# Price histogram (filter out NaNs and extreme outliers for visualization)
prices = df['price_btc'].dropna()
# clip for plotting: remove extremely large outliers > 1 BTC for more readable histogram, but also save full hist separately
prices_clip = prices[prices <= 1.0]
plt.figure(figsize=(8,5))
plt.hist(prices_clip, bins=50, color='C0', edgecolor='k')
plt.xlabel('Price (BTC)')
plt.ylabel('Count')
plt.title('Agora price distribution (values <= 1 BTC)')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'price_hist.png'))
plt.close()

# Save a small CSV summary
pd.Series(summary).to_csv(os.path.join(OUT_DIR, 'summary_stats.csv'))
print('Analysis complete. Outputs saved to:', OUT_DIR)
print('Generated files: generated_tables.tex, paper/figures/price_hist.png, summary_stats.csv')
