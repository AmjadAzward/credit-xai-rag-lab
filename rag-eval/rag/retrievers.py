"""Four interchangeable retrievers. Each exposes .scores(query) -> np.ndarray over chunks."""
import math
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import tokenize


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for c in self.tf for t in c)
        n = len(texts)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query):
        s = np.zeros(len(self.tf))
        for t in set(tokenize(query)):
            if t not in self.idf:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class Tfidf:
    def __init__(self, texts):
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True, lowercase=False)
        self.M = self.vec.fit_transform(texts)

    def scores(self, query):
        return (self.M @ self.vec.transform([query]).T).toarray().ravel()


class LSA:
    """Latent semantic analysis: TF-IDF + truncated SVD (a cheap 'semantic' retriever)."""
    def __init__(self, texts, dims=40):
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True, lowercase=False)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(dims, X.shape[1] - 1, X.shape[0] - 1), random_state=0)
        self.Z = normalize(self.svd.fit_transform(X))

    def scores(self, query):
        q = normalize(self.svd.transform(self.vec.transform([query])))
        return (self.Z @ q.T).ravel()


class HybridRRF:
    """Reciprocal rank fusion of BM25 and LSA."""
    def __init__(self, texts, k=60):
        self.parts, self.k = [BM25(texts), LSA(texts)], k

    def scores(self, query):
        total = 0
        for r in self.parts:
            order = np.argsort(-r.scores(query))
            rank = np.empty(len(order)); rank[order] = np.arange(1, len(order) + 1)
            total = total + 1.0 / (self.k + rank)
        return total


RETRIEVERS = {"bm25": BM25, "tfidf": Tfidf, "lsa": LSA, "hybrid": HybridRRF}
