"""Synthetic lending dataset with a *known* historical bias.

Because we generate the data, we know two ground truths:
  approved       -> what the biased historical process decided (training label)
  approved_fair  -> what would have been decided with no bias term
That lets us measure how much unfairness a trained model inherits.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "age", "income", "loan_amount", "loan_term_months", "credit_score",
    "debt_to_income", "employment_years", "num_late_payments", "has_collateral",
]
PROTECTED = "gender"  # 0 = male, 1 = female (synthetic)


def make_dataset(n: int = 8000, seed: int = 42, bias_strength: float = 0.6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gender = rng.binomial(1, 0.5, n)
    age = np.clip(rng.normal(38, 11, n), 21, 70).round()
    # Income gap between groups -> income becomes a *proxy* for gender.
    income = np.exp(rng.normal(10.9 - 0.30 * gender, 0.45, n)).round(-2)
    employment_years = np.clip(age - 21 - rng.exponential(4, n), 0, 45).round(1)
    credit_score = np.clip(
        rng.normal(650 + 25 * np.log(income / 55000) + 0.8 * employment_years, 55), 300, 850
    ).round()
    loan_amount = (income * rng.uniform(0.1, 1.2, n)).round(-2)
    loan_term = rng.choice([12, 24, 36, 48, 60], n)
    dti = np.clip(rng.normal(0.26, 0.09, n) + 0.08 * (loan_amount / income), 0.02, 0.8).round(3)
    late = rng.poisson(np.clip(1.6 * (720 - credit_score) / 200, 0.05, None))
    collateral = rng.binomial(1, 0.35, n)

    z_fair = (
        0.012 * (credit_score - 650) - 4.0 * (dti - 0.3) - 0.35 * late
        + 0.025 * employment_years + 0.6 * collateral - 1.2 * (loan_amount / income)
        + 0.3 * np.log(income / 55000) - 0.08 * (loan_term / 12)
        + rng.normal(0, 0.4, n)
    )
    z_biased = z_fair - bias_strength * gender
    thr = np.quantile(z_fair, 0.40)

    return pd.DataFrame({
        "age": age, "income": income, "loan_amount": loan_amount,
        "loan_term_months": loan_term, "credit_score": credit_score,
        "debt_to_income": dti, "employment_years": employment_years,
        "num_late_payments": late, "has_collateral": collateral,
        "gender": gender,
        "approved": (z_biased > thr).astype(int),
        "approved_fair": (z_fair > thr).astype(int),
    })
