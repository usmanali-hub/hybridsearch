import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridsearch.bm25 import BM25Index
from hybridsearch.tokenize import stem, tokenize


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(tokenize("Reset, PASSWORD!"), ["reset", "password"])

    def test_stopwords_removed(self):
        self.assertEqual(tokenize("how do I reset my password"), ["reset", "password"])

    def test_stopwords_kept_when_disabled(self):
        self.assertIn("how", tokenize("how to reset", remove_stopwords=False))

    def test_numbers_kept(self):
        self.assertEqual(tokenize("error 429"), ["error", "429"])

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("the and of"), [])

    def test_stem_plural(self):
        self.assertEqual(stem("invoices"), stem("invoice"))
        self.assertEqual(stem("classes"), stem("class"))
        self.assertEqual(stem("taxes"), stem("tax"))

    def test_stem_ing_and_doubled_consonant(self):
        self.assertEqual(stem("resetting"), "reset")
        self.assertEqual(stem("stopping"), "stop")

    def test_stem_short_tokens_untouched(self):
        self.assertEqual(stem("api"), "api")
        self.assertEqual(stem("sso"), "sso")

    def test_stem_ies(self):
        self.assertEqual(stem("policies"), "policy")


class TestBM25(unittest.TestCase):
    DOCS = [
        "the cat sat on the mat",
        "the dog barked at the cat",
        "quantum computers use qubits",
    ]

    def test_exact_match_ranks_first(self):
        idx = BM25Index(self.DOCS)
        self.assertEqual(idx.search("qubits")[0][0], 2)

    def test_hand_computed_score(self):
        # One doc, one term: idf = log(1 + 0.5/1.5), tf factor with
        # |d| = avgdl -> tf*(k1+1)/(tf+k1) = 1*2.5/2.5 = 1.
        idx = BM25Index(["alpha"])
        expected = math.log(1.0 + 0.5 / 1.5)
        self.assertAlmostEqual(idx.scores("alpha")[0], expected, places=12)

    def test_unknown_term_scores_zero(self):
        idx = BM25Index(self.DOCS)
        self.assertEqual(idx.scores("zebra"), [0.0, 0.0, 0.0])

    def test_empty_query_scores_zero(self):
        idx = BM25Index(self.DOCS)
        self.assertEqual(idx.scores(""), [0.0, 0.0, 0.0])
        self.assertEqual(idx.scores("the and"), [0.0, 0.0, 0.0])

    def test_rare_term_beats_common_term(self):
        idx = BM25Index(["common rare", "common common common"])
        self.assertEqual(idx.search("rare")[0][0], 0)
        self.assertGreater(idx.idf["rare"], idx.idf["common"])

    def test_term_frequency_saturates(self):
        idx = BM25Index(["alpha " * 20, "alpha beta gamma delta epsilon zeta eta theta"])
        s = idx.scores("alpha")
        # 20 occurrences must not score anywhere near 20x a single one.
        single = BM25Index(["alpha beta gamma delta epsilon zeta eta theta"])
        self.assertLess(s[0], 3.0 * single.scores("alpha")[0])

    def test_length_normalization(self):
        short = BM25Index(["alpha beta", "alpha " + "filler " * 50])
        s = short.scores("alpha")
        self.assertGreater(s[0], s[1])

    def test_b_zero_disables_length_norm(self):
        idx = BM25Index(["alpha beta", "alpha " + "filler " * 50], b=0.0)
        s = idx.scores("alpha")
        self.assertAlmostEqual(s[0], s[1], places=12)

    def test_ties_keep_corpus_order(self):
        idx = BM25Index(["same text here", "same text here", "same text here"])
        self.assertEqual([i for i, _ in idx.search("same")], [0, 1, 2])

    def test_top_k(self):
        idx = BM25Index(self.DOCS)
        self.assertEqual(len(idx.search("cat", top_k=2)), 2)

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            BM25Index([])
        with self.assertRaises(ValueError):
            BM25Index(["x"], k1=-1)
        with self.assertRaises(ValueError):
            BM25Index(["x"], b=1.5)

    def test_repeated_query_term_counts_twice(self):
        idx = BM25Index(self.DOCS)
        once = idx.scores("qubits")[2]
        twice = idx.scores("qubits qubits")[2]
        self.assertAlmostEqual(twice, 2.0 * once, places=12)


if __name__ == "__main__":
    unittest.main()
