"""Dense retriever: TF-IDF + truncated SVD (latent semantic analysis),
implemented from scratch with power iteration and deflation. Stdlib only.

Why LSA and not hashing character n-grams: character n-grams are a
morphological/lexical signal — they overlap heavily with what BM25
already captures (shared substrings) and cannot bridge a true synonym
gap ("receipt" vs "invoice" share no n-grams). LSA at least has a
mechanism for synonymy: terms that co-occur with similar neighbours
land near each other in the latent space. The honest caveat, measured
in this repo, is that 64 documents give the SVD very little
co-occurrence signal, so the mechanism is weak at this scale. This is
not a neural embedding and is never described as one.

Math: A is the (docs x vocab) TF-IDF matrix with sublinear tf
(1 + log tf), smoothed idf log((1+N)/(1+df)) + 1, rows L2-normalized.
Truncated SVD A ~= U Sigma V^T via power iteration on A^T A with
implicit deflation (the deflated matrix is never materialized; each
matvec subtracts the components found so far). Document vectors are
rows of U Sigma; a query is folded in as q V, so the inner product
approximates q A^T. Cosine similarity ranks documents.

Deterministic: the power-iteration start vectors come from
random.Random(seed), so repeated builds give identical rankings.
"""

from __future__ import annotations

import math
import operator
import random
from collections import Counter

from .tokenize import tokenize


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return list(vec)
    return [x / norm for x in vec]


class DenseIndex:
    def __init__(
        self,
        documents: list[str],
        *,
        n_components: int = 20,
        seed: int = 42,
        max_iter: int = 100,
        tol: float = 1e-8,
    ):
        if not documents:
            raise ValueError("DenseIndex needs at least one document")
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_docs = len(documents)
        doc_tokens = [tokenize(d) for d in documents]
        df: Counter[str] = Counter()
        for tokens in doc_tokens:
            df.update(set(tokens))
        self.vocab = sorted(df)
        self.term_index = {t: i for i, t in enumerate(self.vocab)}
        n = self.n_docs
        self.idf = {
            t: math.log((1.0 + n) / (1.0 + d)) + 1.0 for t, d in df.items()
        }
        # Sparse TF-IDF rows: list of {term_index: weight}, L2-normalized.
        self.rows: list[dict[int, float]] = []
        for tokens in doc_tokens:
            counts = Counter(tokens)
            row = {
                self.term_index[t]: (1.0 + math.log(c)) * self.idf[t]
                for t, c in counts.items()
            }
            norm = math.sqrt(sum(w * w for w in row.values()))
            if norm > 0:
                row = {i: w / norm for i, w in row.items()}
            self.rows.append(row)

        k = min(n_components, self.n_docs, len(self.vocab))
        self.components: list[list[float]] = []  # V columns, each len(vocab)
        self.singular_values: list[float] = []
        self.doc_vectors: list[list[float]] = [[0.0] * k for _ in range(n)]
        rng = random.Random(seed)
        u_cols: list[list[float]] = []

        for comp in range(k):
            v = _normalize([rng.gauss(0.0, 1.0) for _ in self.vocab])
            for _ in range(max_iter):
                u = self._matvec(v, u_cols)          # A_deflated @ v
                sigma = math.sqrt(sum(x * x for x in u))
                if sigma < 1e-12:
                    break
                u_unit = [x / sigma for x in u]
                v_new = _normalize(self._rmatvec(u_unit, u_cols))  # A_deflated^T @ u
                # Sign-align before comparing (SVD sign is arbitrary).
                if sum(map(operator.mul, v_new, v)) < 0:
                    v_new = [-x for x in v_new]
                delta = max(abs(a - b) for a, b in zip(v_new, v)) if v else 0.0
                v = v_new
                if delta < tol:
                    break
            u = self._matvec(v, u_cols)
            sigma = math.sqrt(sum(x * x for x in u))
            if sigma < 1e-12:
                # Rank exhausted; remaining components stay zero.
                self.components.append([0.0] * len(self.vocab))
                self.singular_values.append(0.0)
                u_cols.append([0.0] * n)
                continue
            u_unit = [x / sigma for x in u]
            self.components.append(v)
            self.singular_values.append(sigma)
            u_cols.append(u_unit)
            for i in range(n):
                self.doc_vectors[i][comp] = u_unit[i] * sigma
        self.n_components = k
        self._doc_norms = [
            math.sqrt(sum(x * x for x in vec)) for vec in self.doc_vectors
        ]

    # --- sparse matvecs with implicit deflation -------------------------
    def _matvec(self, v: list[float], u_cols: list[list[float]]) -> list[float]:
        out = [
            sum(w * v[j] for j, w in row.items()) for row in self.rows
        ]
        for c, u in enumerate(u_cols):
            sigma = self.singular_values[c]
            if sigma == 0.0:
                continue
            coeff = sigma * sum(map(operator.mul, self.components[c], v))
            if coeff != 0.0:
                out = [o - coeff * ui for o, ui in zip(out, u)]
        return out

    def _rmatvec(self, u: list[float], u_cols: list[list[float]]) -> list[float]:
        out = [0.0] * len(self.vocab)
        for i, row in enumerate(self.rows):
            ui = u[i]
            if ui == 0.0:
                continue
            for j, w in row.items():
                out[j] += ui * w
        for c, uc in enumerate(u_cols):
            sigma = self.singular_values[c]
            if sigma == 0.0:
                continue
            coeff = sigma * sum(map(operator.mul, uc, u))
            if coeff != 0.0:
                comp = self.components[c]
                out = [o - coeff * cj for o, cj in zip(out, comp)]
        return out

    # --- querying --------------------------------------------------------
    def query_vector(self, query: str) -> list[float]:
        counts = Counter(t for t in tokenize(query) if t in self.term_index)
        q = [0.0] * len(self.vocab)
        for t, c in counts.items():
            q[self.term_index[t]] = (1.0 + math.log(c)) * self.idf[t]
        q = _normalize(q)
        return [
            sum(q[j] * comp[j] for j in range(len(q)) if q[j] != 0.0)
            for comp in self.components
        ]

    def scores(self, query: str) -> list[float]:
        """Cosine similarity of the folded-in query to every document."""
        qv = self.query_vector(query)
        q_norm = math.sqrt(sum(x * x for x in qv))
        if q_norm == 0.0:
            return [0.0] * self.n_docs
        out = []
        for vec, d_norm in zip(self.doc_vectors, self._doc_norms):
            if d_norm == 0.0:
                out.append(0.0)
            else:
                out.append(
                    sum(map(operator.mul, qv, vec)) / (q_norm * d_norm)
                )
        return out

    def search(self, query: str, top_k: int | None = None) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda p: (-p[1], p[0]))
        return ranked if top_k is None else ranked[:top_k]
