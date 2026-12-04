# 2-minute demo video scripts (screen-record with OBS / Loom / QuickTime)

Rule: show a *result*, then explain the *insight*. Never walk through code line by line.

## Video 1 - Explainable credit decisions (≈2:00)
| Time | Show | Say |
|---|---|---|
| 0:00 | App, "Decision" tab | "Banks must explain loan rejections and prove they aren't discriminating. This system does both." |
| 0:15 | Move credit-score / DTI sliders until the decision flips | "Probability updates live; the model never sees gender." |
| 0:35 | Explanation bar chart | "Each bar is that feature's Shapley contribution - they add up exactly to the prediction." |
| 0:55 | Recourse table | "For a rejected applicant it finds the cheapest realistic changes that flip the decision - only things a person can actually change." |
| 1:15 | "Model audit" tab | "The data has a known historical bias. Models that see gender fail the 80% rule." |
| 1:35 | `reports/audit_overview.png` or README table | "Dropping gender helps but proxies leak (AUC 0.63). And the textbook threshold fix looks fair on biased labels but is *worse* against the fair ones." |
| 1:50 | GitHub repo + tests passing | "Everything is tested and reproducible. Link below." |

## Video 2 - RAG with an evaluation harness (≈2:00)
| Time | Show | Say |
|---|---|---|
| 0:00 | App, "Ask" tab, ask an on-topic question | "A small retrieval-augmented assistant over data-science notes, with citations." |
| 0:20 | Expand retrieved chunks | "You can see exactly which chunks produced the answer." |
| 0:35 | Ask "What is the capital of France?" | "It refuses when the documents don't cover the question instead of making something up." |
| 0:50 | "Evaluation results" tab | "Most RAG demos stop here. I measured it: 42 questions, 4 retrievers x 2 chunk sizes." |
| 1:10 | Point at hit@1 / MRR / abstention columns | "Retrieval is near-perfect on this small corpus - so the interesting part is abstention." |
| 1:30 | README "lessons" | "Failure analysis found a stemming bug; my idf-weighting hypothesis turned out *not* to help. I report both." |
| 1:50 | Close | "Next step: a harder corpus and an LLM judge." |
