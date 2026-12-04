"""Actionable recourse: the cheapest realistic changes that flip a rejection.

Only features a person can plausibly change are touched (never age, gender, income,
history). Greedy search picks the move with the best probability-gain per unit cost.
"""
import numpy as np
import pandas as pd

TERMS = [12, 24, 36, 48, 60]


def _moves(cur: pd.Series, rng: pd.Series):
    moves = []
    if cur["credit_score"] < 850:
        new = min(850, cur["credit_score"] + 10)
        moves.append(("credit_score", new, (new - cur["credit_score"]) / rng["credit_score"]))
    if cur["debt_to_income"] > 0.05:
        new = round(max(0.05, cur["debt_to_income"] - 0.02), 3)
        moves.append(("debt_to_income", new, (cur["debt_to_income"] - new) / rng["debt_to_income"]))
    if cur["loan_amount"] > 1000:
        new = max(1000.0, round(cur["loan_amount"] * 0.95, -2))
        if new < cur["loan_amount"]:
            moves.append(("loan_amount", new, (cur["loan_amount"] - new) / rng["loan_amount"]))
    for t in TERMS:
        if t != cur["loan_term_months"]:
            moves.append(("loan_term_months", t, 0.05 + abs(t - cur["loan_term_months"]) / 48 * 0.2))
    if cur["has_collateral"] == 0:
        moves.append(("has_collateral", 1, 0.5))
    return moves


def find_counterfactual(model, x: pd.Series, background: pd.DataFrame, threshold=0.5, max_steps=60) -> dict:
    rng = (background.max() - background.min()).replace(0, 1)
    prob = lambda s: float(model.predict_proba(s.to_frame().T.astype(float))[:, 1][0])
    cur, p = x.copy().astype(float), prob(x.astype(float))
    start_p = p
    for _ in range(max_steps):
        if p >= threshold:
            break
        best = None
        for name, new, cost in _moves(cur, rng):
            trial = cur.copy(); trial[name] = new
            pt = prob(trial)
            if pt - p > 1e-6 and (best is None or (pt - p) / cost > best[0]):
                best = ((pt - p) / cost, name, new, pt)
        if best is None:
            break
        _, name, new, p = best
        cur[name] = new
    changes = {f: (float(x[f]), float(cur[f])) for f in x.index if float(x[f]) != float(cur[f])}
    return {"success": p >= threshold, "start_prob": start_p, "final_prob": p,
            "changes": changes, "final_x": cur}
