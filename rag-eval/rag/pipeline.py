import math
import os
from collections import Counter

import numpy as np

from .chunking import chunk_docs
from .retrievers import RETRIEVERS
from .text import sentences, tokenize


class RAG:
    """retrieve -> (abstain if query is not covered) -> extractive or LLM answer."""

    def __init__(self, docs, retriever="bm25", chunk_size=3, overlap=1, k=3, abstain_threshold=0.0, use_llm=False, cov="plain"):
        self.chunks = chunk_docs(docs, chunk_size, overlap)
        self.retriever = RETRIEVERS[retriever]([c["text"] for c in self.chunks])
        self.k, self.thr, self.use_llm, self.cov_mode = k, abstain_threshold, use_llm, cov
        df = Counter(t for c in self.chunks for t in set(tokenize(c["text"])))
        self.idf = {t: math.log(1 + len(self.chunks) / d) for t, d in df.items()}

    # --- retrieval -------------------------------------------------------
    def retrieve(self, question, k=None):
        s = self.retriever.scores(question)
        order = np.argsort(-s)[: (k or self.k)]
        return [(int(i), float(s[i])) for i in order]

    def coverage(self, question, hits):
        """Share of the question's content terms that appear in the retrieved context."""
        q = set(tokenize(question))
        if not q:
            return 0.0
        ctx = set(t for i, _ in hits for t in tokenize(self.chunks[i]["text"]))
        if self.cov_mode == "plain":
            return len(q & ctx) / len(q)
        # idf-weighted: words the corpus has never seen carry the MOST weight (strong 'not covered' signal),
        # frequent words like 'model' carry little.
        oov = math.log(1 + len(self.chunks) / 0.5)
        w = {t: self.idf.get(t, oov) for t in q}
        return sum(w[t] for t in q & ctx) / sum(w.values())

    # --- generation ------------------------------------------------------
    def extractive(self, question, hits, n=2):
        q, cands = set(tokenize(question)), []
        for rank, (i, _) in enumerate(hits):
            for pos, s in enumerate(sentences(self.chunks[i]["text"])):
                score = sum(self.idf.get(t, 0) for t in q & set(tokenize(s)))
                cands.append((score, -rank, -pos, s, i))
        seen, picked = set(), []
        for score, rk, ps, s, i in sorted(cands, reverse=True):
            if s not in seen and score > 0:
                seen.add(s); picked.append((rk, ps, s, i))
            if len(picked) == n:
                break
        picked.sort(reverse=True)  # restore retrieval-rank / reading order
        return " ".join(p[2] for p in picked), sorted({p[3] for p in picked})

    def llm(self, question, hits):  # optional; needs `pip install anthropic` + ANTHROPIC_API_KEY
        import anthropic
        ctx = "\n\n".join(f"[{self.chunks[i]['doc']}#{self.chunks[i]['idx']}] {self.chunks[i]['text']}" for i, _ in hits)
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("RAG_MODEL", "claude-sonnet-4-6"), max_tokens=400,
            system="Answer ONLY from the context. Cite chunk ids like [doc#n]. If the context does not contain the answer, reply exactly: I don't know.",
            messages=[{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}])
        return msg.content[0].text

    # --- public API ------------------------------------------------------
    def ask(self, question):
        hits = self.retrieve(question)
        cov = self.coverage(question, hits)
        if cov < self.thr:
            return {"answer": "I don't know - the documents don't cover this.", "abstained": True, "coverage": cov, "hits": hits}
        if self.use_llm:
            ans, used = self.llm(question, hits), [i for i, _ in hits]
        else:
            ans, used = self.extractive(question, hits)
        return {"answer": ans, "abstained": False, "coverage": cov, "hits": hits, "sources": used}
