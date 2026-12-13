<div align="center">

![Credit XAI and RAG Lab](assets/banner.svg)

[![Live on Vercel](https://img.shields.io/badge/Live_on-Vercel-111827?style=for-the-badge&logo=vercel)](https://credit-xai-rag-lab.vercel.app)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-E87919?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-E33750?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Jupyter](https://img.shields.io/badge/Jupyter-7044BC?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

**How does historical bias affect a credit model? When should a retrieval system say it doesn't know?**

[Live demo](https://credit-xai-rag-lab.vercel.app) | [Overview](#overview) | [Architecture](#architecture) | [Results](#headline-results) | [Quick start](#quick-start) | [Vercel deployment](#vercel-deployment)

</div>

## Overview

| Project | Explore online | Run locally |
| --- | --- | --- |
| [Credit XAI](credit-xai/) | Change income, loan amount and credit score to see the predicted approval probability. | Inspect Shapley contributions, counterfactuals and group metrics in the [credit notebook](credit-xai/credit_xai_story.ipynb). |
| [RAG evaluation](rag-eval/) | Search 42 questions and compare the expected response with the system's decision to answer or abstain. | Ask new questions and compare BM25, TF-IDF, LSA and hybrid retrieval in the [RAG notebook](rag-eval/rag_eval_story.ipynb). |

> [!NOTE]
> The browser demo reads precomputed results. The synthetic credit model is for teaching and should never guide real lending decisions.

## Architecture

```mermaid
flowchart LR
    A[Synthetic applicants] --> B[Gradient boosting]
    C[10 Markdown notes] --> D[BM25 retrieval]
    D --> E[Coverage check]
    B --> F[export_demo.py]
    E --> F
    F --> G[Browser demo on Vercel]
    style A fill:#0369a1,color:#fff
    style B fill:#0f766e,color:#fff
    style C fill:#7e22ce,color:#fff
    style D fill:#be185d,color:#fff
    style E fill:#b45309,color:#fff
    style F fill:#4338ca,color:#fff
    style G fill:#111827,color:#fff
```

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

> [!WARNING]
> The corpus and questions share an author. Test coverage scores also informed the abstention investigation, so the reported refusal rate may be optimistic.

## Quick start

```bash
git clone https://github.com/AmjadAzward/credit-xai-rag-lab.git
cd credit-xai-rag-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r credit-xai/requirements.txt -r rag-eval/requirements.txt
python run_tests.py credit-xai
python run_tests.py rag-eval
```

Launch either app from the repository root. Use separate terminals to run both.

```bash
(cd credit-xai && streamlit run app.py)
(cd rag-eval && streamlit run app_rag.py --server.port 8502)
```

## Vercel deployment

Vercel serves the files in [public](public/) with the settings in [vercel.json](vercel.json). After changing the models or corpus, regenerate the data and preview it locally.

```bash
python export_demo.py
python -m http.server 8000 --directory public
```

Open [localhost:8000](http://localhost:8000), check both panels and commit the updated JSON. Push to main to deploy through the connected GitHub repository. See [deployment options](DEPLOY.md) for hosting the full Streamlit apps.
