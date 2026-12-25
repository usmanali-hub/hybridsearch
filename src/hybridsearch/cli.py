"""CLI: search / tune / evaluate.

  python -m hybridsearch search "how do I reset my password" [--method rrf]
  python -m hybridsearch tune        # dev split only, prints both grids
  python -m hybridsearch evaluate    # tune on dev, report test once
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import load_corpus, load_queries, validate
from .engine import METHODS, HybridSearch, evaluate, tune

METRIC_KEYS = ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5")


def _load():
    corpus = load_corpus()
    dev = load_queries("dev")
    test = load_queries("test")
    validate(corpus, dev, test)
    return corpus, dev, test


def _fmt_metrics(m: dict[str, float]) -> str:
    return "  ".join(f"{k}={m[k]:.3f}" for k in METRIC_KEYS)


def cmd_search(args: argparse.Namespace) -> int:
    corpus, dev, _ = _load()
    engine = HybridSearch(corpus)
    tuning = tune(engine, dev)
    engine.alpha, engine.rrf_k = tuning.best_alpha, tuning.best_rrf_k
    print(f"(tuned on dev: alpha={engine.alpha:.2f}, rrf_k={engine.rrf_k})")
    for rank, (doc, score) in enumerate(
        engine.search(args.query, method=args.method, top_k=args.top_k), start=1
    ):
        print(f"{rank}. [{doc.id}] {doc.title}  score={score:.4f}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    corpus, dev, _ = _load()
    engine = HybridSearch(corpus)
    tuning = tune(engine, dev)
    print(f"Dev split: {len(dev)} queries (test split untouched)")
    print("\nWeighted fusion, alpha = weight on BM25:")
    for alpha, m in tuning.alpha_table:
        mark = "  <- best" if alpha == tuning.best_alpha else ""
        print(f"  alpha={alpha:.2f}  {_fmt_metrics(m)}{mark}")
    print("\nReciprocal Rank Fusion:")
    for k, m in tuning.rrf_table:
        mark = "  <- best" if k == tuning.best_rrf_k else ""
        print(f"  k={k:<4}  {_fmt_metrics(m)}{mark}")
    print(f"\nChosen: alpha={tuning.best_alpha:.2f}, rrf_k={tuning.best_rrf_k}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    corpus, dev, test = _load()
    engine = HybridSearch(corpus)
    tuning = tune(engine, dev)
    engine.alpha, engine.rrf_k = tuning.best_alpha, tuning.best_rrf_k
    print(
        f"Tuned on dev ({len(dev)} queries): alpha={engine.alpha:.2f}, "
        f"rrf_k={engine.rrf_k}"
    )
    results = evaluate(engine, test)
    print(f"\nHeld-out test split: {len(test)} queries")
    header = f"{'method':<10} " + " ".join(f"{k:>9}" for k in METRIC_KEYS)
    header += f" {'mean ms':>9} {'p95 ms':>9}"
    print(header)
    for r in results:
        row = f"{r.method:<10} " + " ".join(f"{r.metrics[k]:>9.3f}" for k in METRIC_KEYS)
        row += f" {r.mean_latency_ms:>9.3f} {r.p95_latency_ms:>9.3f}"
        print(row)
    for qtype in ("lexical", "paraphrase"):
        n = sum(1 for q in test if q.qtype == qtype)
        print(f"\nTest {qtype} queries ({n}):")
        for r in results:
            print(f"  {r.method:<10} {_fmt_metrics(r.by_type[qtype])}")
    if args.json:
        payload = {
            "alpha": engine.alpha,
            "rrf_k": engine.rrf_k,
            "dev_queries": len(dev),
            "test_queries": len(test),
            "results": [
                {
                    "method": r.method,
                    "metrics": r.metrics,
                    "by_type": r.by_type,
                    "mean_latency_ms": r.mean_latency_ms,
                    "p95_latency_ms": r.p95_latency_ms,
                }
                for r in results
            ],
        }
        print("\n" + json.dumps(payload, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hybridsearch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="search the corpus")
    p_search.add_argument("query")
    p_search.add_argument("--method", choices=METHODS, default="weighted")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    p_tune = sub.add_parser("tune", help="grid-search alpha and RRF k on dev")
    p_tune.set_defaults(func=cmd_tune)

    p_eval = sub.add_parser("evaluate", help="tune on dev, report held-out test")
    p_eval.add_argument("--json", action="store_true", help="also print JSON")
    p_eval.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
