import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridsearch.fusion import (
    minmax_normalize,
    rank_scores,
    ranks_from_scores,
    rrf_fusion,
    weighted_fusion,
)
from hybridsearch.metrics import (
    evaluate_rankings,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestFusion(unittest.TestCase):
    def test_minmax_basic(self):
        self.assertEqual(minmax_normalize([2.0, 4.0, 6.0]), [0.0, 0.5, 1.0])

    def test_minmax_constant_scores(self):
        self.assertEqual(minmax_normalize([3.0, 3.0]), [0.0, 0.0])
        self.assertEqual(minmax_normalize([]), [])

    def test_weighted_alpha_one_is_bm25_order(self):
        fused = weighted_fusion([10.0, 0.0, 5.0], [0.0, 1.0, 0.5], alpha=1.0)
        self.assertEqual([i for i, _ in rank_scores(fused)], [0, 2, 1])

    def test_weighted_alpha_zero_is_dense_order(self):
        fused = weighted_fusion([10.0, 0.0, 5.0], [0.0, 1.0, 0.5], alpha=0.0)
        self.assertEqual([i for i, _ in rank_scores(fused)], [1, 2, 0])

    def test_weighted_alpha_half_values(self):
        fused = weighted_fusion([0.0, 10.0], [1.0, 0.0], alpha=0.5)
        self.assertEqual(fused, [0.5, 0.5])

    def test_weighted_invalid(self):
        with self.assertRaises(ValueError):
            weighted_fusion([1.0], [1.0, 2.0], alpha=0.5)
        with self.assertRaises(ValueError):
            weighted_fusion([1.0], [1.0], alpha=1.5)

    def test_ranks_from_scores(self):
        self.assertEqual(ranks_from_scores([0.1, 0.9, 0.5]), [3, 1, 2])
        self.assertEqual(ranks_from_scores([1.0, 1.0]), [1, 2])  # corpus order

    def test_rrf_agreement_wins(self):
        # Doc 0 is rank 1 in both; it must win for any k.
        fused = rrf_fusion([5.0, 4.0, 0.0], [0.9, 0.1, 0.8], k=60)
        self.assertEqual(rank_scores(fused)[0][0], 0)

    def test_rrf_hand_computed(self):
        # ranks: bm25 [1,2], dense [2,1], k=60 -> both 1/61 + 1/62.
        fused = rrf_fusion([2.0, 1.0], [0.0, 1.0], k=60)
        self.assertAlmostEqual(fused[0], 1 / 61 + 1 / 62, places=12)
        self.assertAlmostEqual(fused[0], fused[1], places=12)

    def test_rrf_small_k_rewards_top_rank(self):
        # Doc 0: ranks (1, 10); doc 1: ranks (2, 2). Small k favours the
        # single top rank, large k favours the consistently-second doc.
        bm25 = [10.0, 9.0] + [float(i) for i in range(8, 0, -1)]   # doc0=1, doc1=2
        dense = [0.0, 8.0, 9.0] + [float(i) for i in range(7, 0, -1)]  # doc0=10, doc1=2
        small = rrf_fusion(bm25, dense, k=0)
        large = rrf_fusion(bm25, dense, k=1000)
        self.assertGreater(small[0], small[1])
        self.assertGreater(large[1], large[0])

    def test_rrf_invalid(self):
        with self.assertRaises(ValueError):
            rrf_fusion([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            rrf_fusion([1.0], [1.0], k=-1)


class TestMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["a", "b", "c"], {"b"}, 1), 0.0)
        self.assertEqual(recall_at_k(["a", "b", "c"], {"b"}, 3), 1.0)
        self.assertEqual(recall_at_k(["a", "b", "c"], {"a", "c"}, 2), 0.5)

    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["a", "b"], {"a"}), 1.0)
        self.assertEqual(reciprocal_rank(["a", "b"], {"b"}), 0.5)
        self.assertEqual(reciprocal_rank(["a", "b"], {"z"}), 0.0)

    def test_ndcg_perfect_and_worst(self):
        self.assertEqual(ndcg_at_k(["a", "b", "c"], {"a"}, 5), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["b", "c", "a"], {"a"}, 5), 0.5, places=12)

    def test_ndcg_two_gold(self):
        # Both gold in top 2 -> 1.0; one at rank 2 only -> partial.
        self.assertEqual(ndcg_at_k(["a", "b", "c"], {"a", "b"}, 5), 1.0)
        self.assertLess(ndcg_at_k(["c", "a", "b"], {"a", "b"}, 5), 1.0)

    def test_metrics_invalid(self):
        with self.assertRaises(ValueError):
            recall_at_k(["a"], set(), 1)
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], {"a"}, 0)
        with self.assertRaises(ValueError):
            evaluate_rankings([], [])

    def test_evaluate_rankings_means(self):
        m = evaluate_rankings([["a", "b"], ["b", "a"]], [{"a"}, {"a"}])
        self.assertEqual(m["recall@1"], 0.5)
        self.assertEqual(m["recall@3"], 1.0)
        self.assertEqual(m["mrr"], 0.75)
        self.assertIn("ndcg@5", m)


if __name__ == "__main__":
    unittest.main()
