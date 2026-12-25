"""Retrieval metrics: recall@k, MRR, nDCG@k. Binary relevance."""

from __future__ import annotations

import math


def recall_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        raise ValueError("gold set must be non-empty")
    if k < 1:
        raise ValueError("k must be >= 1")
    return len(set(ranked_ids[:k]) & gold) / len(gold)


def reciprocal_rank(ranked_ids: list[str], gold: set[str]) -> float:
    for i, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        raise ValueError("gold set must be non-empty")
    if k < 1:
        raise ValueError("k must be >= 1")
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, doc_id in enumerate(ranked_ids[:k], start=1)
        if doc_id in gold
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate_rankings(
    rankings: list[list[str]], golds: list[set[str]]
) -> dict[str, float]:
    """Mean metrics over queries."""
    if len(rankings) != len(golds):
        raise ValueError("rankings and golds must align")
    if not rankings:
        raise ValueError("no queries to evaluate")
    n = len(rankings)
    return {
        "recall@1": sum(recall_at_k(r, g, 1) for r, g in zip(rankings, golds)) / n,
        "recall@3": sum(recall_at_k(r, g, 3) for r, g in zip(rankings, golds)) / n,
        "recall@5": sum(recall_at_k(r, g, 5) for r, g in zip(rankings, golds)) / n,
        "mrr": sum(reciprocal_rank(r, g) for r, g in zip(rankings, golds)) / n,
        "ndcg@5": sum(ndcg_at_k(r, g, 5) for r, g in zip(rankings, golds)) / n,
    }
