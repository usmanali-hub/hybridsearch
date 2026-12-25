"""Hybrid search engine plus the naive substring baseline, and the
tuning / evaluation harness.

Method names used everywhere (CLI, tables, tests):
  substring  naive baseline: count of query content-words appearing as
             a substring of the document text
  bm25       BM25 only
  dense      TF-IDF + truncated SVD (LSA) only
  weighted   alpha * minmax(bm25) + (1-alpha) * minmax(dense)
  rrf        Reciprocal Rank Fusion with constant k
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .bm25 import BM25Index
from .data import Document, Query
from .dense import DenseIndex
from .fusion import rank_scores, rrf_fusion, weighted_fusion
from .metrics import evaluate_rankings
from .tokenize import tokenize

METHODS = ("substring", "bm25", "dense", "weighted", "rrf")
ALPHA_GRID = [round(0.05 * i, 2) for i in range(21)]  # 0.00 .. 1.00
RRF_K_GRID = [1, 5, 10, 20, 30, 60, 100]


class HybridSearch:
    def __init__(
        self,
        corpus: list[Document],
        *,
        alpha: float = 0.5,
        rrf_k: int = 60,
        n_components: int = 20,
    ):
        if not corpus:
            raise ValueError("corpus must be non-empty")
        self.corpus = corpus
        self.alpha = alpha
        self.rrf_k = rrf_k
        texts = [d.index_text for d in corpus]
        self.bm25 = BM25Index(texts)
        self.dense = DenseIndex(texts, n_components=n_components)
        self._lower_texts = [t.lower() for t in texts]

    # --- per-method score vectors ---------------------------------------
    def substring_scores(self, query: str) -> list[float]:
        terms = tokenize(query, stemming=False)
        return [
            float(sum(1 for t in terms if t in text))
            for text in self._lower_texts
        ]

    def scores(self, query: str, method: str) -> list[float]:
        if method == "substring":
            return self.substring_scores(query)
        if method == "bm25":
            return self.bm25.scores(query)
        if method == "dense":
            return self.dense.scores(query)
        if method == "weighted":
            return weighted_fusion(
                self.bm25.scores(query), self.dense.scores(query), self.alpha
            )
        if method == "rrf":
            return rrf_fusion(
                self.bm25.scores(query), self.dense.scores(query), self.rrf_k
            )
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")

    def search(
        self, query: str, method: str = "weighted", top_k: int = 5
    ) -> list[tuple[Document, float]]:
        ranked = rank_scores(self.scores(query, method))
        return [(self.corpus[i], s) for i, s in ranked[:top_k]]

    def ranking_ids(self, query: str, method: str) -> list[str]:
        return [self.corpus[i].id for i, _ in rank_scores(self.scores(query, method))]


@dataclass
class MethodResult:
    method: str
    metrics: dict[str, float]
    by_type: dict[str, dict[str, float]]
    mean_latency_ms: float
    p95_latency_ms: float


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(pct / 100.0 * len(ordered))) - 1))
    return ordered[idx]


def evaluate(
    engine: HybridSearch,
    queries: list[Query],
    methods: tuple[str, ...] = METHODS,
    *,
    latency_repeats: int = 20,
) -> list[MethodResult]:
    """Metrics + per-query-type breakdown + latency for each method.
    Fusion latency includes both retrievers, as a caller would pay it."""
    results = []
    for method in methods:
        rankings = [engine.ranking_ids(q.text, method) for q in queries]
        golds = [set(q.gold) for q in queries]
        by_type: dict[str, dict[str, float]] = {}
        for qtype in sorted({q.qtype for q in queries}):
            idx = [i for i, q in enumerate(queries) if q.qtype == qtype]
            by_type[qtype] = evaluate_rankings(
                [rankings[i] for i in idx], [golds[i] for i in idx]
            )
        latencies_ms: list[float] = []
        for q in queries:
            engine.scores(q.text, method)  # warm-up
            for _ in range(latency_repeats):
                start = time.perf_counter()
                engine.scores(q.text, method)
                latencies_ms.append((time.perf_counter() - start) * 1000.0)
        results.append(
            MethodResult(
                method=method,
                metrics=evaluate_rankings(rankings, golds),
                by_type=by_type,
                mean_latency_ms=statistics.fmean(latencies_ms),
                p95_latency_ms=_percentile(latencies_ms, 95),
            )
        )
    return results


@dataclass
class TuningResult:
    alpha_table: list[tuple[float, dict[str, float]]]  # (alpha, dev metrics)
    rrf_table: list[tuple[int, dict[str, float]]]      # (k, dev metrics)
    best_alpha: float
    best_rrf_k: int


def _pick_best(rows: list[tuple[object, dict[str, float]]]) -> object:
    """Highest dev MRR; ties broken by recall@5, then by the smaller
    parameter value (rows are generated in ascending parameter order,
    and max() keeps the first maximum)."""
    return max(rows, key=lambda r: (r[1]["mrr"], r[1]["recall@5"]))[0]


def tune(engine: HybridSearch, dev_queries: list[Query]) -> TuningResult:
    """Grid-search alpha and RRF k on the DEV split only.

    This function must never receive test queries: the held-out test
    set is evaluated once, afterwards, with the parameters chosen here.
    Selection metric is dev MRR (tie: dev recall@5, then smaller value).
    """
    golds = [set(q.gold) for q in dev_queries]
    bm25_all = [engine.bm25.scores(q.text) for q in dev_queries]
    dense_all = [engine.dense.scores(q.text) for q in dev_queries]

    def metrics_for(score_lists: list[list[float]]) -> dict[str, float]:
        rankings = [
            [engine.corpus[i].id for i, _ in rank_scores(s)] for s in score_lists
        ]
        return evaluate_rankings(rankings, golds)

    alpha_table = [
        (a, metrics_for([weighted_fusion(b, d, a) for b, d in zip(bm25_all, dense_all)]))
        for a in ALPHA_GRID
    ]
    rrf_table = [
        (k, metrics_for([rrf_fusion(b, d, k) for b, d in zip(bm25_all, dense_all)]))
        for k in RRF_K_GRID
    ]
    return TuningResult(
        alpha_table=alpha_table,
        rrf_table=rrf_table,
        best_alpha=_pick_best(alpha_table),  # type: ignore[arg-type]
        best_rrf_k=_pick_best(rrf_table),    # type: ignore[arg-type]
    )
