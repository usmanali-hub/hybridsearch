import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridsearch.dense import DenseIndex

DOCS = [
    "cats and dogs are common pets",
    "dogs need walks and cats need litter",
    "quantum computers use qubits and superposition",
    "superposition and entanglement in quantum systems",
    "fresh bread needs flour yeast and water",
    "baking bread at home with flour",
]


class TestDense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = DenseIndex(DOCS, n_components=4)

    def test_exact_topic_ranks_first(self):
        self.assertIn(self.idx.search("qubits")[0][0], (2, 3))

    def test_scores_are_cosines(self):
        for s in self.idx.scores("cats and dogs"):
            self.assertGreaterEqual(s, -1.000001)
            self.assertLessEqual(s, 1.000001)

    def test_unknown_query_scores_zero(self):
        self.assertEqual(self.idx.scores("zebra xylophone"), [0.0] * len(DOCS))

    def test_empty_query_scores_zero(self):
        self.assertEqual(self.idx.scores(""), [0.0] * len(DOCS))

    def test_deterministic_across_builds(self):
        again = DenseIndex(DOCS, n_components=4)
        self.assertEqual(
            [i for i, _ in self.idx.search("bread flour")],
            [i for i, _ in again.search("bread flour")],
        )
        for a, b in zip(self.idx.singular_values, again.singular_values):
            self.assertAlmostEqual(a, b, places=9)

    def test_singular_values_descending_nonnegative(self):
        sv = self.idx.singular_values
        self.assertEqual(sv, sorted(sv, reverse=True))
        self.assertTrue(all(s >= 0 for s in sv))

    def test_components_are_unit_vectors(self):
        for comp in self.idx.components:
            if any(comp):
                self.assertAlmostEqual(
                    math.sqrt(sum(x * x for x in comp)), 1.0, places=6
                )

    def test_components_approximately_orthogonal(self):
        comps = [c for c in self.idx.components if any(c)]
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                dot = sum(a * b for a, b in zip(comps[i], comps[j]))
                self.assertLess(abs(dot), 0.05)

    def test_n_components_capped_by_corpus(self):
        idx = DenseIndex(["only one document here"], n_components=20)
        self.assertEqual(idx.n_components, 1)
        self.assertEqual(len(idx.doc_vectors[0]), 1)

    def test_related_doc_beats_unrelated(self):
        scores = self.idx.scores("pets")
        # "pets" appears only in doc 0; doc 1 (cats/dogs) should beat
        # the bread and quantum docs through co-occurrence.
        self.assertGreater(scores[1], scores[4])
        self.assertGreater(scores[1], scores[2])

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            DenseIndex([])
        with self.assertRaises(ValueError):
            DenseIndex(["x"], n_components=0)

    def test_top_k(self):
        self.assertEqual(len(self.idx.search("cats", top_k=3)), 3)

    def test_query_vector_length(self):
        self.assertEqual(len(self.idx.query_vector("cats")), 4)


if __name__ == "__main__":
    unittest.main()
