"""Group-fairness metrics, proxy-leakage test and a post-processing mitigation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def group_report(y_true, y_pred, group, y_fair=None) -> pd.DataFrame:
    y_true, y_pred, group = map(np.asarray, (y_true, y_pred, group))
    rows = []
    for g in np.unique(group):
        m = group == g
        yt, yp = y_true[m], y_pred[m]
        row = {
            "group": g, "n": int(m.sum()), "approval_rate": yp.mean(),
            "tpr": yp[yt == 1].mean() if (yt == 1).any() else np.nan,
            "fpr": yp[yt == 0].mean() if (yt == 0).any() else np.nan,
        }
        if y_fair is not None:
            yf = np.asarray(y_fair)[m]
            row["wrongly_rejected"] = ((yp == 0) & (yf == 1)).sum() / max((yf == 1).sum(), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def summary(report: pd.DataFrame) -> dict:
    ar, tpr, fpr = report["approval_rate"], report["tpr"], report["fpr"]
    return {
        "demographic_parity_diff": float(ar.max() - ar.min()),   # 0 is ideal
        "disparate_impact_ratio": float(ar.min() / ar.max()),    # >= 0.8 = "80% rule"
        "equal_opportunity_diff": float(tpr.max() - tpr.min()),  # 0 is ideal
        "equalized_odds_diff": float(max(tpr.max() - tpr.min(), fpr.max() - fpr.min())),
    }


def proxy_leakage_auc(X: pd.DataFrame, group) -> float:
    """Can the *blind* feature set predict the protected attribute? AUC 0.5 = no, 1.0 = fully."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    p = cross_val_predict(clf, X, np.asarray(group), cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(group, p))


def fit_group_thresholds(y_true, proba, group, grid=np.linspace(0.05, 0.95, 181)) -> dict:
    """Pick a per-group threshold so every group reaches the same TPR (equal opportunity)."""
    y_true, proba, group = map(np.asarray, (y_true, proba, group))
    target = (proba[y_true == 1] >= 0.5).mean()
    out = {}
    for g in np.unique(group):
        m = (group == g) & (y_true == 1)
        tprs = np.array([(proba[m] >= t).mean() for t in grid])
        out[int(g)] = float(grid[np.argmin(np.abs(tprs - target))])
    return out


def apply_thresholds(proba, group, thr_map: dict):
    thr = np.array([thr_map[int(g)] for g in np.asarray(group)])
    return (np.asarray(proba) >= thr).astype(int)
