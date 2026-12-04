"""Model factories, evaluation helpers and the production training routine."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, PROTECTED, make_dataset
from . import fairness

MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "gboost": lambda: HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.08, max_iter=250, random_state=0),
}


def split(df, seed=0):
    strat = df["approved"] * 2 + df[PROTECTED]
    train, tmp = train_test_split(df, test_size=0.4, stratify=strat, random_state=seed)
    val, test = train_test_split(tmp, test_size=0.5, stratify=tmp["approved"] * 2 + tmp[PROTECTED], random_state=seed)
    return train, val, test


def evaluate(proba, df, pred=None):
    """Predictive + fairness metrics for one set of predictions."""
    pred = (proba >= 0.5).astype(int) if pred is None else pred
    rep = fairness.group_report(df["approved"], pred, df[PROTECTED], df["approved_fair"])
    out = {"auc": roc_auc_score(df["approved"], proba),
           "accuracy": accuracy_score(df["approved"], pred),
           "f1": f1_score(df["approved"], pred)}
    out.update(fairness.summary(rep))
    out["wrongly_rejected_gap"] = float(rep["wrongly_rejected"].max() - rep["wrongly_rejected"].min())
    return out, rep


def train_production(seed=0, bias_strength=0.6, model_name="gboost"):
    """Blind (protected attribute excluded) model + everything the app/audit needs."""
    df = make_dataset(seed=42, bias_strength=bias_strength)
    train, val, test = split(df, seed)
    model = MODELS[model_name]()
    model.fit(train[FEATURES], train["approved"])
    return {"model": model, "features": FEATURES, "train": train, "val": val, "test": test}
