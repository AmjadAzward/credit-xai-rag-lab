"""End-to-end demo: train -> compare -> audit fairness -> mitigate -> explain -> recourse."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from credit_xai import fairness
from credit_xai.counterfactual import find_counterfactual
from credit_xai.data import FEATURES, PROTECTED
from credit_xai.explain import permutation_importance_df, shapley_values
from credit_xai.models import MODELS, evaluate, split
from credit_xai.data import make_dataset

os.makedirs("reports", exist_ok=True)
pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format)

df = make_dataset(seed=42)
train, val, test = split(df)
print(f"Rows: train={len(train)} val={len(val)} test={len(test)} | approval rate={df.approved.mean():.1%}")

# 1) Train 4 variants: {logreg, gboost} x {aware of gender, blind}
rows, fitted = [], {}
for name, factory in MODELS.items():
    for aware in (True, False):
        feats = FEATURES + ([PROTECTED] if aware else [])
        m = factory().fit(train[feats], train["approved"])
        metrics, rep = evaluate(m.predict_proba(test[feats])[:, 1], test)
        tag = f"{name}-{'aware' if aware else 'blind'}"
        fitted[tag] = (m, feats, rep)
        rows.append({"model": tag, **metrics})
table = pd.DataFrame(rows).set_index("model")
print("\n== 1. Model comparison (test set) ==\n", table)

# 2) Proxy leakage: removing 'gender' is not enough if other features encode it
leak = fairness.proxy_leakage_auc(test[FEATURES], test[PROTECTED])
print(f"\n== 2. Proxy leakage: gender predictable from 'blind' features with AUC = {leak:.3f} (0.5 = no leakage)")

# 3) Fairness audit of the chosen production model (gboost-blind)
model, feats, rep = fitted["gboost-blind"]
print("\n== 3. Audit by group (0=male, 1=female) ==\n", rep)
print("   wrongly_rejected = share of applicants who deserved approval (fair label) but were rejected")

# 4) Mitigation: per-group thresholds fitted on the validation set, evaluated on test
p_val = model.predict_proba(val[feats])[:, 1]
thr = fairness.fit_group_thresholds(val["approved"], p_val, val[PROTECTED])
p_test = model.predict_proba(test[feats])[:, 1]
mit_metrics, mit_rep = evaluate(p_test, test, fairness.apply_thresholds(p_test, test[PROTECTED], thr))
print(f"\n== 4. Mitigation (group thresholds {thr}) ==\n", mit_rep)
print("   before:", {k: round(v, 3) for k, v in table.loc['gboost-blind'].items()})
print("   after :", {k: round(v, 3) for k, v in mit_metrics.items()})
print("   CAUTION: equal-opportunity is measured against the *biased* historical labels. It improves on that\n"
      "   yardstick (equal_opportunity_diff down) but gets WORSE against the fair labels (wrongly_rejected_gap up)\n"
      "   and widens the approval gap. Fairness metrics are only as trustworthy as the labels behind them.")

# 5) Global explanation
imp = permutation_importance_df(model, test[feats], test["approved"])
print("\n== 5. Global feature importance (permutation, AUC drop) ==\n", imp)

# 6) Local explanation + recourse for one rejected applicant
rejected = test[(p_test < 0.35)].iloc[0]
x = rejected[feats]
phi, base, pred = shapley_values(model, x, train[feats])
print(f"\n== 6. Rejected applicant: P(approve) = {pred:.2f} (population baseline {base:.2f}) ==")
print(pd.DataFrame({"value": x, "contribution": phi}).sort_values("contribution"))
cf = find_counterfactual(model, x, train[feats])
print(f"\n   Recourse found: {cf['success']}  P(approve) {cf['start_prob']:.2f} -> {cf['final_prob']:.2f}")
for f, (a, b) in cf["changes"].items():
    print(f"   - {f}: {a:g} -> {b:g}")

# ---- plots ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
table[["demographic_parity_diff", "equal_opportunity_diff", "wrongly_rejected_gap"]].plot.bar(ax=ax[0])
ax[0].set_ylim(0, 0.4); ax[0].set_title("Fairness gaps by model (lower = fairer)"); ax[0].tick_params(axis="x", rotation=25)
imp.set_index("feature")["importance"][::-1].plot.barh(ax=ax[1], color="#4C78A8")
ax[1].set_title("Global importance (permutation)")
plt.tight_layout(); plt.savefig("reports/audit_overview.png", dpi=140); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
phi.sort_values().plot.barh(ax=ax, color=["#D9534F" if v < 0 else "#5CB85C" for v in phi.sort_values()])
ax.set_title(f"Why was this applicant rejected? P(approve)={pred:.2f}")
ax.set_xlabel("Contribution to approval probability")
plt.tight_layout(); plt.savefig("reports/local_explanation.png", dpi=140); plt.close()

with open("reports/metrics.json", "w") as f:
    json.dump({"comparison": table.to_dict("index"), "proxy_leakage_auc": leak,
               "group_thresholds": thr, "after_mitigation": mit_metrics}, f, indent=2)
print("\nSaved reports/audit_overview.png, reports/local_explanation.png, reports/metrics.json")
