"""Grid-evaluate retrievers x chunk sizes. Abstention threshold is tuned on DEV, scored on TEST."""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rag.chunking import load_docs
from rag.evaluate import answer_metrics, balanced_abstention, retrieval_metrics
from rag.pipeline import RAG

pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.2f}".format)
GRID = [i / 20 for i in range(0, 21)]
docs = load_docs("data/docs")
items = json.load(open("data/eval_set.json"))
dev = [x for x in items if x["split"] == "dev"]
test = [x for x in items if x["split"] == "test"]
print(f"{len(docs)} docs | eval: {sum(x['answerable'] for x in items)} answerable + "
      f"{sum(not x['answerable'] for x in items)} unanswerable (dev {len(dev)} / test {len(test)})\n")


def pick_threshold(rag):
    """Midpoint of the plateau of best-scoring thresholds on DEV (max-margin, not the arbitrary edge)."""
    scores = []
    for t in GRID:
        rag.thr = t
        scores.append(balanced_abstention(rag, dev))
    best = [t for t, s in zip(GRID, scores) if s >= max(scores) - 1e-9]
    return float(best[len(best) // 2])


rows, all_misses = [], {}
for name, size in itertools.product(["bm25", "tfidf", "lsa", "hybrid"], [2, 4]):
    rag = RAG(docs, retriever=name, chunk_size=size, overlap=1)
    ret = retrieval_metrics(rag, items)
    rag.thr = pick_threshold(rag)
    ans, misses = answer_metrics(rag, test)
    rows.append({"retriever": name, "chunk": size, "thr": rag.thr, **ret, **ans})
    all_misses[f"{name}-{size}"] = misses

table = pd.DataFrame(rows).sort_values(["mrr", "answer_hit"], ascending=False).reset_index(drop=True)
print(table.to_string())
champ = f"{table.loc[0, 'retriever']}-{table.loc[0, 'chunk']}"
print(f"\nBest by MRR: {champ}. Test-split answer failures for it: {len(all_misses[champ])}")
for m in all_misses[champ]:
    print(f"  [{m['id']}] {m['question']} -> {m['answer']}")

print("\n== Abstention ablation (bm25, chunk=2) ==")
abl = []
for cov in ("plain", "idf"):
    rag = RAG(docs, retriever="bm25", chunk_size=2, overlap=1, cov=cov)
    c = np.array([rag.coverage(x["question"], rag.retrieve(x["question"])) for x in items])
    auc = roc_auc_score([x["answerable"] for x in items], c)           # threshold-free, all 42 questions
    rag.thr = pick_threshold(rag)
    easy = [x for x in test if x["answerable"] or x.get("kind") == "easy"]
    hard = [x for x in test if x["answerable"] or x.get("kind") == "hard"]
    ae, _ = answer_metrics(rag, easy); ah, _ = answer_metrics(rag, hard)
    abl.append({"coverage": cov, "auroc_all": auc, "thr": rag.thr, "keep_answerable": 1 - ae["false_abstain"],
                "refuse_offtopic(test)": ae["correct_abstain"], "refuse_adjacent(test)": ah["correct_abstain"]})
print(pd.DataFrame(abl).to_string(index=False))
table.to_csv("reports/results.csv", index=False)
json.dump(all_misses, open("reports/failures.json", "w"), indent=1)
print("\nSaved reports/results.csv and reports/failures.json")
