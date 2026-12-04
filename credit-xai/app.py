"""Streamlit app:  streamlit run app.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from credit_xai import fairness
from credit_xai.counterfactual import find_counterfactual
from credit_xai.data import FEATURES, PROTECTED
from credit_xai.explain import permutation_importance_df, shapley_values
from credit_xai.models import evaluate, train_production

st.set_page_config(page_title="Explainable Credit Decisions", page_icon="🏦", layout="wide")


@st.cache_resource(show_spinner="Training model...")
def load():
    return train_production()


@st.cache_data(show_spinner="Computing audit...")
def audit(_art):
    m, test = _art["model"], _art["test"]
    proba = m.predict_proba(test[FEATURES])[:, 1]
    metrics, rep = evaluate(proba, test)
    imp = permutation_importance_df(m, test[FEATURES], test["approved"])
    leak = fairness.proxy_leakage_auc(test[FEATURES], test[PROTECTED])
    return metrics, rep, imp, leak


art = load()
model, train = art["model"], art["train"]

st.title("🏦 Explainable Credit Decisions")
st.caption("Synthetic data with a known historical bias. Decision + explanation + recourse + fairness audit.")

with st.sidebar:
    st.header("Applicant")
    income = st.slider("Annual income", 15000, 250000, 60000, 1000)
    age = st.slider("Age", 21, 70, 35)
    emp = st.slider("Years employed", 0.0, 45.0, 6.0, 0.5)
    score = st.slider("Credit score", 300, 850, 640)
    late = st.slider("Late payments", 0, 8, 2)
    loan = st.slider("Loan amount", 1000, 200000, 30000, 500)
    term = st.select_slider("Term (months)", [12, 24, 36, 48, 60], value=36)
    dti = st.slider("Debt-to-income", 0.02, 0.80, 0.34, 0.01)
    coll = st.checkbox("Has collateral", False)

x = pd.Series({"age": age, "income": income, "loan_amount": loan, "loan_term_months": term,
               "credit_score": score, "debt_to_income": dti, "employment_years": emp,
               "num_late_payments": late, "has_collateral": int(coll)})[FEATURES].astype(float)

tab1, tab2 = st.tabs(["Decision & explanation", "Model audit"])

with tab1:
    p = float(model.predict_proba(x.to_frame().T)[:, 1][0])
    approved = p >= 0.5
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Probability of approval", f"{p:.1%}")
        (st.success if approved else st.error)("APPROVED" if approved else "REJECTED")
        st.caption("The model never sees gender. Threshold = 50%.")
    with c2:
        phi, base, _ = shapley_values(model, x, train[FEATURES], n_perm=200)
        phi = phi.sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.barh(phi.index, phi.values, color=["#D9534F" if v < 0 else "#5CB85C" for v in phi.values])
        ax.set_xlabel(f"Effect on approval probability (population baseline {base:.0%})")
        ax.set_title("Why this decision?")
        plt.tight_layout(); st.pyplot(fig)

    if not approved:
        st.subheader("What could change the outcome?")
        cf = find_counterfactual(model, x, train[FEATURES])
        if cf["changes"]:
            rows = [{"feature": f, "current": a, "suggested": b} for f, (a, b) in cf["changes"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            msg = f"Probability {cf['start_prob']:.0%} → {cf['final_prob']:.0%}"
            (st.success if cf["success"] else st.warning)(msg + ("" if cf["success"] else " (still below threshold)"))
        else:
            st.warning("No realistic single-feature changes improve this application.")
        st.caption("Only actionable features are changed (never age, income, history or gender).")

with tab2:
    metrics, rep, imp, leak = audit(art)
    a, b, c, d = st.columns(4)
    a.metric("AUC", f"{metrics['auc']:.3f}")
    b.metric("Disparate-impact ratio", f"{metrics['disparate_impact_ratio']:.2f}", help="≥ 0.80 passes the 80% rule")
    c.metric("Equal-opportunity gap", f"{metrics['equal_opportunity_diff']:.3f}")
    d.metric("Proxy-leakage AUC", f"{leak:.3f}", help="How well non-protected features predict gender (0.5 = none)")

    rep = rep.rename(index={0: "male", 1: "female"})
    st.subheader("By group")
    st.dataframe(rep.style.format("{:.3f}", subset=[c for c in rep.columns if c != "n"]))
    st.caption("wrongly_rejected = share of applicants who deserved approval under the bias-free label but were rejected.")

    st.subheader("Global feature importance")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    imp.set_index("feature")["importance"][::-1].plot.barh(ax=ax, color="#4C78A8")
    ax.set_xlabel("AUC drop when feature is shuffled")
    plt.tight_layout(); st.pyplot(fig)
