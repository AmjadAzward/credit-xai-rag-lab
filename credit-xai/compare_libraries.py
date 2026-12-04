"""Cross-check this repo's from-scratch implementations against fairlearn and shap.
   pip install fairlearn shap && python compare_libraries.py
Skips gracefully if a library is missing."""
import numpy as np
import pandas as pd

from credit_xai import fairness
from credit_xai.data import FEATURES, PROTECTED
from credit_xai.explain import shapley_values
from credit_xai.models import evaluate, train_production

art = train_production()
model, train, test = art["model"], art["train"], art["test"]
proba = model.predict_proba(test[FEATURES])[:, 1]
pred = (proba >= 0.5).astype(int)
ours = fairness.summary(fairness.group_report(test["approved"], pred, test[PROTECTED]))

print("== fairness metrics: ours vs fairlearn ==")
try:
    from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
    fl = {"demographic_parity_diff": demographic_parity_difference(test["approved"], pred, sensitive_features=test[PROTECTED]),
          "equalized_odds_diff": equalized_odds_difference(test["approved"], pred, sensitive_features=test[PROTECTED])}
    for k, v in fl.items():
        print(f"  {k:26} ours={ours[k]:.4f}  fairlearn={v:.4f}  match={np.isclose(ours[k], v, atol=1e-6)}")
except ImportError:
    print("  fairlearn not installed - skipped")

print("\n== Shapley: ours vs shap (mean |value| ranking on 40 test rows) ==")
try:
    import shap
    from scipy.stats import spearmanr
    f = lambda d: model.predict_proba(pd.DataFrame(d, columns=FEATURES))[:, 1]
    sample = test[FEATURES].iloc[:40]
    sv = shap.Explainer(f, train[FEATURES].sample(100, random_state=0))(sample.to_numpy()).values
    mine = np.array([shapley_values(model, r, train[FEATURES], n_perm=200)[0].values for _, r in sample.iterrows()])
    a, b = np.abs(sv).mean(0), np.abs(mine).mean(0)
    print(pd.DataFrame({"shap": a, "ours": b}, index=FEATURES).round(4))
    print(f"  Spearman rank correlation = {spearmanr(a, b)[0]:.3f}")
except ImportError:
    print("  shap not installed - skipped")
except Exception as e:
    print(f"  shap comparison failed: {type(e).__name__}: {e}")
