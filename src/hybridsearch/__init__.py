"""hybridsearch: BM25 plus dense (TF-IDF + truncated SVD), tuned on a
dev split and measured once on a held-out test split."""

from .bm25 import BM25Index
from .data import Document, Query, load_corpus, load_queries
from .dense import DenseIndex
from .engine import METHODS, HybridSearch, evaluate, tune
from .fusion import rrf_fusion, weighted_fusion

__all__ = [
    "BM25Index",
    "DenseIndex",
    "Document",
    "HybridSearch",
    "METHODS",
    "Query",
    "evaluate",
    "load_corpus",
    "load_queries",
    "rrf_fusion",
    "tune",
    "weighted_fusion",
]

__version__ = "0.1.0"
