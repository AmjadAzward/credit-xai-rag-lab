"""Model explanations with no heavy dependencies.

* permutation_importance_df -> global importance
* shapley_values            -> local, model-agnostic Shapley attributions via permutation
                               sampling (same quantity SHAP estimates, so values are
                               additive: base + sum(phi) ~= prediction)
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_df(model, X, y, n_repeats=8, seed=0) -> pd.DataFrame:
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=seed)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def shapley_values(model, x: pd.Series, background: pd.DataFrame, n_perm=300, seed=0):
    """Returns (phi: Series, base_prob, predicted_prob)."""
    cols = list(x.index)
    xv = x.to_numpy(dtype=float)
    bg = background[cols].to_numpy(dtype=float)
    d, rng = len(cols), np.random.default_rng(seed)

    perms = np.array([rng.permutation(d) for _ in range(n_perm)])
    cur = bg[rng.integers(0, len(bg), n_perm)].copy()
    rows = np.empty((n_perm, d + 1, d))
    rows[:, 0, :] = cur
    for k in range(d):
        idx = perms[:, k]
        cur[np.arange(n_perm), idx] = xv[idx]
        rows[:, k + 1, :] = cur

    probs = model.predict_proba(pd.DataFrame(rows.reshape(-1, d), columns=cols))[:, 1]
    probs = probs.reshape(n_perm, d + 1)
    phi = np.zeros(d)
    np.add.at(phi, perms.ravel(), np.diff(probs, axis=1).ravel())
    return pd.Series(phi / n_perm, index=cols), float(probs[:, 0].mean()), float(probs[:, -1].mean())
