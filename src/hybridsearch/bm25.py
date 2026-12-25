"""BM25 implemented from scratch (Robertson/Spärck Jones).

Score for document d and query q:
    sum over terms t in q of  idf(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*|d|/avgdl))
with the non-negative IDF variant  log(1 + (N - df + 0.5) / (df + 0.5)).
"""

from __future__ import annotations

import math
from collections import Counter

from .tokenize import tokenize


class BM25Index:
    def __init__(self, documents: list[str], *, k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25Index needs at least one document")
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.n_docs = len(documents)
        self.avgdl = sum(self.doc_len) / self.n_docs if self.n_docs else 0.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.df = dict(df)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - d + 0.5) / (d + 0.5))
            for term, d in df.items()
        }

    def scores(self, query: str) -> list[float]:
        """BM25 score for every document, in corpus order."""
        q_terms = tokenize(query)
        out = [0.0] * self.n_docs
        if not q_terms or self.avgdl == 0.0:
            return out
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] += idf * tf * (self.k1 + 1.0) / denom
        return out

    def search(self, query: str, top_k: int | None = None) -> list[tuple[int, float]]:
        """Ranked (doc_index, score) pairs, best first. Ties keep corpus order."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda p: (-p[1], p[0]))
        return ranked if top_k is None else ranked[:top_k]
