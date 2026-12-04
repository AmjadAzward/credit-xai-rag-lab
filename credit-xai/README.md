# Explainable & Fairness-Audited Credit Decisions

An end-to-end ML project: train → explain → audit fairness → mitigate → give applicants actionable recourse → serve in an app.

Data is **synthetic with a known, injected historical bias** against one group, so we hold two ground truths:
`approved` (biased history, the training label) and `approved_fair` (what an unbiased process would decide).
That lets us measure how much unfairness a model inherits, which is impossible with real data.

[Open the project story notebook](credit_xai_story.ipynb) for a reproducible walkthrough and key plots.

## Run it
```bash
pip install -r requirements.txt
python run_demo.py          # full pipeline, prints results, writes reports/
streamlit run app.py        # interactive decision + explanation + audit app
```

## What's inside
| Module | What it does |
|---|---|
| `credit_xai/data.py` | Synthetic lending data with proxy features and injected bias |
| `credit_xai/models.py` | Logistic regression + gradient boosting, evaluation, train/val/test split |
| `credit_xai/explain.py` | Permutation importance; Shapley-value local explanations (permutation sampling, additive: base + Σφ = prediction) |
| `credit_xai/fairness.py` | Demographic parity, disparate impact (80% rule), equal opportunity, proxy-leakage test, group-threshold mitigation |
| `credit_xai/counterfactual.py` | Greedy actionable recourse: cheapest realistic changes that flip a rejection |
| `app.py` | Streamlit UI: applicant sliders → decision, "why", recourse, model audit |

## Findings (from `python run_demo.py`, test set)
| Model | AUC | Disparate-impact ratio | Wrongly-rejected gap |
|---|---|---|---|
| logreg, sees gender | 0.968 | 0.58 | 0.29 |
| gboost, sees gender | 0.965 | 0.60 | 0.26 |
| logreg, blind | 0.953 | 0.87 | 0.04 |
| **gboost, blind (production)** | 0.948 | 0.83 | 0.07 |

1. **Models trained on biased labels reproduce the bias.** Models that see gender fail the 80% rule.
2. **"Fairness through unawareness" is only partial.** Dropping gender cuts most of the gap, but other features still predict gender (AUC ≈ 0.63) so some bias leaks through proxies.
3. **A textbook fix can backfire.** Per-group thresholds equalize true-positive rates against the *biased* labels, but against the *fair* labels the wrongly-rejected gap grows (0.07 → 0.17) and the approval gap widens. Fairness metrics are only as trustworthy as the labels behind them.
4. Group-specific thresholds also require using the protected attribute at decision time, which can be illegal (disparate treatment) in many jurisdictions. The app therefore uses the blind model with one threshold.

## Limitations (be upfront about these in interviews)
- Synthetic data: real-world bias is messier and the fair label is never observable.
- Only one protected attribute with two groups; no intersectional analysis.
- Shapley values are sampled estimates (300 permutations); they are exact in expectation, additive here, but noisy for small sample counts.
- Recourse is greedy and assumes a fixed model; it does not model how other features would move in practice.

## Ideas to extend
- Repeat the German Credit audit across multiple splits and confidence intervals.
- Add reweighing or adversarial debiasing as in-training mitigation.
- Add calibration curves, drift monitoring, and an MLflow experiment log.
- Phase 2: the RAG assistant with an evaluation harness.

## Real data & library cross-checks
```bash
python run_real.py                    # German Credit via OpenML (needs internet)
python run_real.py --csv credit_g.csv # or from a local CSV with the same columns
pip install fairlearn shap && python compare_libraries.py   # verify my metrics/Shapley against the libraries
python run_tests.py .                 # or: pytest tests
```
Real data has no "fair" label, so only group gaps (not ground-truth wrongful rejections) can be measured there.

Verified German Credit result: 1,000 rows, 61 one-hot-encoded features, 70.0% good-credit labels. The following uses one stratified 70/30 split (`random_state=0`), with a 0.5 decision threshold:

| Protected group | Model | AUC | Disparate-impact ratio | Equal-opportunity gap |
|---|---|---:|---:|---:|
| Age (<25) | gboost-aware | 0.767 | 0.738 | 0.292 |
| Age (<25) | gboost-blind | 0.761 | 0.960 | 0.166 |
| Female | gboost-aware | 0.780 | 0.793 | 0.103 |
| Female | gboost-blind | 0.764 | 0.838 | 0.050 |

Proxy-leakage AUC is 0.768 for age group and 0.683 for sex. These gaps describe predictions against historical labels; they do not establish whether the outcomes are fair. This is a single split, so treat the values as illustrative rather than stable estimates.

The optional-library cross-check also ran on the synthetic test set: Fairlearn matched demographic-parity difference (0.0958) and equalized-odds difference (0.1050) within 1e-6; SHAP and this implementation's mean absolute feature attributions had Spearman rank correlation 1.000 over 40 test rows.
