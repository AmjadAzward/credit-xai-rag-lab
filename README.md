# Data Science Portfolio

| Project | What it demonstrates |
|---|---|
| [`credit-xai/`](credit-xai) ([story notebook](credit-xai/credit_xai_story.ipynb)) | Supervised learning, Shapley explanations, actionable recourse, fairness auditing & mitigation, app |
| [`rag-eval/`](rag-eval) ([story notebook](rag-eval/rag_eval_story.ipynb)) | Retrieval-augmented QA built from scratch (BM25 / TF-IDF / LSA / hybrid), abstention, and a proper **evaluation harness** |

## Headline results
**credit-xai** (synthetic data, known injected bias; test set)
- Models that see gender reproduce the bias: disparate-impact ratio 0.58-0.60 (fails the 80% rule). Gender-blind: 0.83-0.87, because proxy features still leak (AUC 0.63).
- Per-group thresholds equalize error rates against the *biased* labels but widen the gap against the *fair* labels. Fairness metrics are only as good as the labels.

**credit-xai** (German Credit / OpenML, 1,000 rows; one stratified 70/30 split)
| Protected group | Model | AUC | Disparate-impact ratio | Equal-opportunity gap |
|---|---|---:|---:|---:|
| Age (<25) | gboost-aware | 0.767 | 0.738 | 0.292 |
| Age (<25) | gboost-blind | 0.761 | 0.960 | 0.166 |
| Female | gboost-aware | 0.780 | 0.793 | 0.103 |
| Female | gboost-blind | 0.764 | 0.838 | 0.050 |

These are group-gap measurements against the dataset's historical credit labels, not evidence of ground-truth discrimination or fairness. Non-protected features still predict age group (AUC 0.768) and sex (AUC 0.683); removing the direct feature does not remove its proxies.

**Library cross-check** (synthetic held-out data)
- Fairlearn agrees with the from-scratch demographic-parity difference (0.0958) and equalized-odds difference (0.1050), both within 1e-6.
- Mean absolute Shapley feature rankings from this implementation and SHAP have Spearman correlation 1.000 over 40 test rows.

**rag-eval** (10 docs, 42 questions = 30 answerable + 12 unanswerable, dev/test split)
- Retrieval is saturated on this small corpus (best config: hit@1 = MRR = 1.00, test answer-keyword hit 1.00); chunk size 2 beats 4 slightly.
- Abstention is the hard part: 83% of unanswerable test questions refused (100% off-topic, 67% for in-domain-adjacent ones like "how do CNNs learn features?").
- Failure analysis found a stemming bug (resample vs resampling). Fixing it moved answer accuracy 0.93 -> 1.00 on the first eval set.
- My hypothesis that IDF-weighted coverage would improve abstention was **wrong** (AUROC 0.96 vs 0.98 for the plain version), so the plain one is the default.

## Honest status - what was and wasn't verified
| Verified here | Not verified here |
|---|---|
| Both pipelines run end to end; 11 unit tests pass (`python run_tests.py <project>`) | Live deployment and recorded demo videos |
| Shapley additivity, fairness math, counterfactual and RAG logic have tests | Optional LLM answer mode (requires an API key) and Docker build |
| Both Streamlit apps start and pass their local HTTP health checks | GitHub push and CI run (this workspace has no Git metadata) |
| German Credit / OpenML run and `fairlearn` / `shap` cross-check | Real private documents and a larger, independently written RAG test set |
| Eval grid, ablation and failure analysis reproducible via `python run_eval.py` | |

Caveats: the RAG benchmark is small and written by the same author as the corpus, so retrieval scores are optimistic; I looked at test-split coverage scores while diagnosing abstention, so the 83% is slightly optimistic too - the threshold-free AUROC is the fairer number.

See [`DEPLOY.md`](DEPLOY.md) to put the apps online and [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for the 2-minute video scripts.
