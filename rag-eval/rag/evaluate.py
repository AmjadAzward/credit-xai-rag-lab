import numpy as np


def _unique_docs(rag, hits):
    out = []
    for i, _ in hits:
        d = rag.chunks[i]["doc"]
        if d not in out:
            out.append(d)
    return out


def retrieval_metrics(rag, items):
    """hit@k and MRR over answerable questions (gold = source document)."""
    h1 = h3 = h5 = rr = 0.0
    ans = [x for x in items if x["answerable"]]
    for x in ans:
        docs = _unique_docs(rag, rag.retrieve(x["question"], k=20))
        r = docs.index(x["gold_doc"]) + 1 if x["gold_doc"] in docs else None
        h1 += r == 1; h3 += bool(r and r <= 3); h5 += bool(r and r <= 5); rr += 1 / r if r else 0
    n = len(ans)
    return {"hit@1": h1 / n, "hit@3": h3 / n, "hit@5": h5 / n, "mrr": rr / n}


def answer_metrics(rag, items):
    """answer_hit: a gold keyword appears in the answer. Abstention is scored separately."""
    hit = false_abs = corr_abs = 0
    n_ans = n_un = 0
    misses = []
    for x in items:
        out = rag.ask(x["question"])
        if x["answerable"]:
            n_ans += 1
            ok = (not out["abstained"]) and any(k in out["answer"].lower() for k in x["keywords"])
            hit += ok; false_abs += out["abstained"]
            if not ok:
                misses.append({"id": x["id"], "question": x["question"], "abstained": out["abstained"],
                               "answer": out["answer"][:160],
                               "top_doc": rag.chunks[out["hits"][0][0]]["doc"], "gold_doc": x["gold_doc"]})
        else:
            n_un += 1; corr_abs += out["abstained"]
    return ({"answer_hit": hit / n_ans, "false_abstain": false_abs / n_ans,
             "correct_abstain": corr_abs / max(n_un, 1)}, misses)


def balanced_abstention(rag, items):
    """Mean of (answerable kept) and (unanswerable refused) - used to pick the threshold on dev."""
    keep = [not rag.ask(x["question"])["abstained"] for x in items if x["answerable"]]
    refuse = [rag.ask(x["question"])["abstained"] for x in items if not x["answerable"]]
    return (np.mean(keep) + np.mean(refuse)) / 2
