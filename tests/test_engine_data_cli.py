import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridsearch import cli
from hybridsearch.data import Document, Query, load_corpus, load_queries, validate
from hybridsearch.engine import ALPHA_GRID, METHODS, RRF_K_GRID, HybridSearch, evaluate, tune

SMALL = [
    Document("d1", "Reset password", "Use the forgot password link to reset your password by email."),
    Document("d2", "Refund policy", "Refunds are issued to the original payment method within ten days."),
    Document("d3", "Shipping", "Orders ship in two days with tracking by email."),
    Document("d4", "Warranty", "Devices include a two year warranty against factory defects."),
]


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus()
        cls.dev = load_queries("dev")
        cls.test = load_queries("test")

    def test_corpus_size(self):
        self.assertGreaterEqual(len(self.corpus), 60)

    def test_query_counts_and_split(self):
        self.assertGreaterEqual(len(self.dev) + len(self.test), 40)
        dev_ids = {q.id for q in self.dev}
        test_ids = {q.id for q in self.test}
        self.assertFalse(dev_ids & test_ids)

    def test_both_query_types_in_each_split(self):
        for split in (self.dev, self.test):
            types = {q.qtype for q in split}
            self.assertEqual(types, {"lexical", "paraphrase"})

    def test_validate_passes_on_shipped_data(self):
        validate(self.corpus, self.dev, self.test)  # must not raise

    def test_validate_rejects_unknown_gold(self):
        bad = [Query("X1", "anything", ("no-such-doc",), "lexical")]
        with self.assertRaises(ValueError):
            validate(self.corpus, bad)

    def test_load_queries_rejects_bad_split(self):
        with self.assertRaises(ValueError):
            load_queries("validation")


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = HybridSearch(SMALL, n_components=3)

    def test_search_returns_documents(self):
        results = self.engine.search("reset my password", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0].id, "d1")

    def test_every_method_ranks_all_docs(self):
        for method in METHODS:
            ranking = self.engine.ranking_ids("refund payment", method)
            self.assertEqual(sorted(ranking), ["d1", "d2", "d3", "d4"], method)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.scores("x", "magic")

    def test_substring_baseline_counts_terms(self):
        scores = self.engine.substring_scores("password email")
        self.assertEqual(scores[0], 2.0)  # both terms in d1
        self.assertEqual(scores[1], 0.0)

    def test_empty_corpus_rejected(self):
        with self.assertRaises(ValueError):
            HybridSearch([])

    def test_evaluate_shape(self):
        queries = [
            Query("q1", "reset password", ("d1",), "lexical"),
            Query("q2", "money back to my card", ("d2",), "paraphrase"),
        ]
        results = evaluate(self.engine, queries, latency_repeats=2)
        self.assertEqual([r.method for r in results], list(METHODS))
        for r in results:
            self.assertIn("recall@1", r.metrics)
            self.assertEqual(set(r.by_type), {"lexical", "paraphrase"})
            self.assertGreaterEqual(r.mean_latency_ms, 0.0)
            self.assertGreaterEqual(r.p95_latency_ms, 0.0)

    def test_tune_grids_and_choice(self):
        queries = [
            Query("q1", "reset password", ("d1",), "lexical"),
            Query("q2", "refund payment method", ("d2",), "lexical"),
            Query("q3", "ship my order with tracking", ("d3",), "lexical"),
        ]
        result = tune(self.engine, queries)
        self.assertEqual([a for a, _ in result.alpha_table], ALPHA_GRID)
        self.assertEqual([k for k, _ in result.rrf_table], RRF_K_GRID)
        self.assertIn(result.best_alpha, ALPHA_GRID)
        self.assertIn(result.best_rrf_k, RRF_K_GRID)
        # Chosen alpha must attain the best dev MRR in the table.
        best_mrr = max(m["mrr"] for _, m in result.alpha_table)
        chosen = dict(result.alpha_table)[result.best_alpha]
        self.assertEqual(chosen["mrr"], best_mrr)


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(argv)
        return code, buf.getvalue()

    def test_search_command(self):
        code, out = self.run_cli(["search", "how do I reset my password"])
        self.assertEqual(code, 0)
        self.assertIn("reset-password", out)

    def test_search_method_flag(self):
        code, out = self.run_cli(["search", "refund", "--method", "rrf", "--top-k", "3"])
        self.assertEqual(code, 0)
        self.assertIn("refund-policy", out)

    def test_tune_command_mentions_dev_only(self):
        code, out = self.run_cli(["tune"])
        self.assertEqual(code, 0)
        self.assertIn("alpha=", out)
        self.assertIn("Chosen:", out)

    def test_evaluate_command(self):
        code, out = self.run_cli(["evaluate"])
        self.assertEqual(code, 0)
        for method in METHODS:
            self.assertIn(method, out)
        self.assertIn("lexical", out)
        self.assertIn("paraphrase", out)


if __name__ == "__main__":
    unittest.main()
