"""Regenerate the browser demo from both projects. Run from repository root."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.extend(["credit-xai", "rag-eval"])
from credit_xai.models import train_production
from rag.chunking import load_docs
from rag.pipeline import RAG

art = train_production()
rows = [[35, income, loan, 36, score, .34, 6, 2, 0]
        for income in range(30000, 120001, 5000)
        for loan in range(5000, 80001, 5000)
        for score in range(400, 851, 10)]
frame = pd.DataFrame(rows, columns=art["features"])
values = art["model"].predict_proba(frame)[:, 1]
credit = {f"{r[1]}-{r[2]}-{r[4]}": round(p * 100, 2) for r, p in zip(rows, values)}

rag = RAG(load_docs("rag-eval/data/docs"), retriever="bm25", chunk_size=2)
rag.thr = .45
cases = []
for item in json.loads(Path("rag-eval/data/eval_set.json").read_text()):
    out = rag.ask(item["question"])
    cases.append(dict(question=item["question"], answer=out["answer"],
                      coverage=round(out["coverage"] * 100), split=item["split"],
                      expected=item["answerable"], refused=out["abstained"],
                      source=rag.chunks[out["hits"][0][0]]["doc"]))
Path("public/demo.json").write_text(json.dumps(dict(credit=credit, cases=cases)))
