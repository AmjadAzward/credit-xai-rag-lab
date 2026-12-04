"""Adapter for the real UCI/OpenML German Credit dataset ('credit-g', 1000 rows).

fetch_german_credit() needs internet; prepare_german_credit() is pure and is unit-tested
against a schema-identical fake frame, so only the download itself is network-dependent.
Note: real data has NO 'fair' label - you can measure group gaps, but not ground-truth wrongful rejections.
"""
import pandas as pd


def fetch_german_credit() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml
    return fetch_openml("credit-g", version=1, as_frame=True, parser="auto").frame


def prepare_german_credit(raw: pd.DataFrame, young_cutoff: int = 25):
    """-> X (all numeric, one-hot), y (1 = good credit), groups {'young': 0/1, 'female': 0/1}."""
    df = raw.copy()
    y = (df["class"].astype(str).str.lower() == "good").astype(int)
    groups = {
        "young": (df["age"].astype(float) < young_cutoff).astype(int),
        # 'female' is a substring of nothing else in this column, but 'male' is a substring of 'female' -> test 'female'
        "female": df["personal_status"].astype(str).str.contains("female", case=False).astype(int),
    }
    X = df.drop(columns=["class"])
    cats = list(X.select_dtypes(include=["category", "object"]).columns)
    X = pd.get_dummies(X, columns=cats, dtype=float).astype(float)
    return X, y, groups


def blind_columns(X: pd.DataFrame, attr: str) -> list:
    """Columns left after removing the raw source of a protected attribute (proxies remain!)."""
    drop = {"young": lambda c: c == "age", "female": lambda c: c.startswith("personal_status_")}[attr]
    return [c for c in X.columns if not drop(c)]
