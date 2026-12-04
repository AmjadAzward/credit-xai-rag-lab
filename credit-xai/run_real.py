"""Audit on real German Credit data.   python run_real.py            (downloads via OpenML)
                                       python run_real.py --csv credit_g.csv   (offline file, same columns)"""
import argparse

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from credit_xai import fairness
from credit_xai.explain import permutation_importance_df
from credit_xai.models import MODELS
from credit_xai.real_data import blind_columns, fetch_german_credit, prepare_german_credit

pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format)
ap = argparse.ArgumentParser(); ap.add_argument("--csv"); args = ap.parse_args()
try:
    raw = pd.read_csv(args.csv) if args.csv else fetch_german_credit()
except Exception as e:  # no internet / OpenML down
    raise SystemExit(f"Could not load data ({type(e).__name__}: {e}).\n"
                     "Download 'credit-g' from OpenML (https://www.openml.org/d/31) as CSV and run with --csv <file>.")
X, y, groups = prepare_german_credit(raw)
print(f"German Credit: {len(X)} rows, {X.shape[1]} features after one-hot, good-credit rate {y.mean():.1%}")

for attr, g in groups.items():
    print(f"\n==================== protected attribute: {attr} (share = {g.mean():.1%}) ====================")
    idx_tr, idx_te = train_test_split(X.index, test_size=0.3, random_state=0, stratify=y * 2 + g)
    rows = []
    for name, factory in MODELS.items():
        for aware in (True, False):
            cols = list(X.columns) if aware else blind_columns(X, attr)
            m = factory().fit(X.loc[idx_tr, cols], y[idx_tr])
            p = m.predict_proba(X.loc[idx_te, cols])[:, 1]
            rep = fairness.group_report(y[idx_te], (p >= 0.5).astype(int), g[idx_te])
            rows.append({"model": f"{name}-{'aware' if aware else 'blind'}",
                         "auc": roc_auc_score(y[idx_te], p), **fairness.summary(rep)})
    print(pd.DataFrame(rows).set_index("model"))
    cols = blind_columns(X, attr)
    print(f"proxy leakage AUC (can blind features predict {attr}?): {fairness.proxy_leakage_auc(X.loc[idx_te, cols], g[idx_te]):.3f}")
    m = MODELS["gboost"]().fit(X.loc[idx_tr, cols], y[idx_tr])
    print("top blind-model features:\n", permutation_importance_df(m, X.loc[idx_te, cols], y[idx_te]).head(6).to_string(index=False))
