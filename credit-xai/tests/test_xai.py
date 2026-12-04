import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pandas as pd
from credit_xai import fairness
from credit_xai.counterfactual import find_counterfactual
from credit_xai.data import FEATURES, PROTECTED, make_dataset
from credit_xai.explain import shapley_values
from credit_xai.models import evaluate, train_production
from credit_xai.real_data import blind_columns, prepare_german_credit

ART = train_production()


def test_dataset_has_injected_bias():
    df = make_dataset()
    g = df.groupby(PROTECTED)
    assert g["approved"].mean()[1] < g["approved"].mean()[0] - 0.05          # biased labels hurt group 1
    assert abs(g["approved_fair"].mean()[1] - g["approved_fair"].mean()[0]) < 0.12  # fair labels roughly balanced


def test_fairness_metrics_on_toy_data():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0]); g = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    s = fairness.summary(fairness.group_report(y, pred, g))
    assert np.isclose(s["demographic_parity_diff"], 0.5 - 0.25)
    assert np.isclose(s["equal_opportunity_diff"], 1.0 - 0.5)
    assert np.isclose(s["disparate_impact_ratio"], 0.25 / 0.5)


def test_shapley_values_are_additive():
    m, tr, te = ART["model"], ART["train"], ART["test"]
    for i in range(5):
        phi, base, pred = shapley_values(m, te[FEATURES].iloc[i], tr[FEATURES], n_perm=200, seed=i)
        assert abs(base + phi.sum() - pred) < 1e-9


def test_group_thresholds_shrink_equal_opportunity_gap():
    m, val, te = ART["model"], ART["val"], ART["test"]
    thr = fairness.fit_group_thresholds(val["approved"], m.predict_proba(val[FEATURES])[:, 1], val[PROTECTED])
    p = m.predict_proba(te[FEATURES])[:, 1]
    before, _ = evaluate(p, te)
    after, _ = evaluate(p, te, fairness.apply_thresholds(p, te[PROTECTED], thr))
    assert after["equal_opportunity_diff"] < before["equal_opportunity_diff"]


def test_counterfactual_only_changes_actionable_features_and_helps():
    m, tr, te = ART["model"], ART["train"], ART["test"]
    p = m.predict_proba(te[FEATURES])[:, 1]
    x = te[FEATURES][p < 0.4].iloc[0].astype(float)
    cf = find_counterfactual(m, x, tr[FEATURES])
    assert cf["final_prob"] > cf["start_prob"]
    assert set(cf["changes"]) <= {"credit_score", "debt_to_income", "loan_amount", "loan_term_months", "has_collateral"}


def _fake_credit_g(n=60):
    r = np.random.default_rng(0)
    return pd.DataFrame({
        "checking_status": r.choice(["<0", "0<=X<200", "no checking"], n), "duration": r.integers(6, 60, n),
        "credit_amount": r.integers(500, 15000, n), "personal_status": r.choice(
            ["male single", "female div/dep/mar", "male mar/wid", "male div/sep"], n),
        "age": r.integers(19, 70, n), "housing": r.choice(["own", "rent", "for free"], n),
        "class": r.choice(["good", "bad"], n)})


def test_german_credit_preparation():
    raw = _fake_credit_g()
    X, y, g = prepare_german_credit(raw)
    assert X.dtypes.eq(float).all() and "class" not in X and len(X) == len(y) == len(raw)
    assert (g["young"] == (raw["age"] < 25).astype(int)).all()
    assert (g["female"] == raw["personal_status"].str.startswith("female").astype(int)).all()  # 'male' trap handled
    assert "age" not in blind_columns(X, "young")
    assert not any(c.startswith("personal_status_") for c in blind_columns(X, "female"))
