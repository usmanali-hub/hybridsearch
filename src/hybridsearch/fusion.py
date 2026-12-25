"""Fusion of BM25 and dense rankings.

Two methods, both standard:
- Weighted score fusion: per-query min-max normalize each retriever's
  scores to [0, 1], then alpha * bm25 + (1 - alpha) * dense.
  alpha is the weight on BM25; alpha=1 is BM25 only, alpha=0 dense only.
- Reciprocal Rank Fusion (RRF, Cormack et al. 2009):
  score(d) = sum over retrievers of 1 / (k + rank(d)), rank 1-based.
  RRF ignores score scales entirely, which makes it robust when one
  retriever's scores are poorly calibrated — and blind when one
  retriever is simply much better than the other.
"""

from __future__ import annotations


def minmax_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.0] * len(scores)
    span = hi - lo
    return [(s - lo) / span for s in scores]


def weighted_fusion(
    bm25_scores: list[float], dense_scores: list[float], alpha: float
) -> list[float]:
    if len(bm25_scores) != len(dense_scores):
        raise ValueError("score lists must have the same length")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    b = minmax_normalize(bm25_scores)
    d = minmax_normalize(dense_scores)
    return [alpha * bi + (1.0 - alpha) * di for bi, di in zip(b, d)]


def ranks_from_scores(scores: list[float]) -> list[int]:
    """1-based rank of each document; ties broken by corpus order."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = [0] * len(scores)
    for rank, idx in enumerate(order, start=1):
        ranks[idx] = rank
    return ranks


def rrf_fusion(
    bm25_scores: list[float], dense_scores: list[float], k: int = 60
) -> list[float]:
    if len(bm25_scores) != len(dense_scores):
        raise ValueError("score lists must have the same length")
    if k < 0:
        raise ValueError("k must be >= 0")
    rb = ranks_from_scores(bm25_scores)
    rd = ranks_from_scores(dense_scores)
    return [
        1.0 / (k + rb[i]) + 1.0 / (k + rd[i]) for i in range(len(bm25_scores))
    ]


def rank_scores(scores: list[float]) -> list[tuple[int, float]]:
    """Ranked (doc_index, score) pairs, best first, ties by corpus order."""
    return sorted(enumerate(scores), key=lambda p: (-p[1], p[0]))
