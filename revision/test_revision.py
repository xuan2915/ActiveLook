import unittest
from revision.frozen import use_third, arm, select_span
from revision.temporal import cue, interval, radius
from revision.single_symmetric import choose, predict_row


class RevisionTests(unittest.TestCase):
    def test_question(self):
        self.assertTrue(use_third('What color is the sauce?'))
        self.assertFalse(use_third('What happens next?'))
        self.assertFalse(use_third('What happens? 1. color'))

    def test_time(self):
        self.assertEqual(cue('At 1:39?'), ('absolute', 99, 99))
        self.assertIsNone(interval('At 1:39?', None, 30))
        self.assertIsNone(interval('What does the clock show at 1:39?', None, 300))
        self.assertAlmostEqual(radius(10, 10), 8 / 6)

    def test_rank(self):
        r = dict(pred=[[0, 5], [80, 92], [81, 90]], conf_verifier=[.5, .5, .5],
                 duration=120, scale_sources=['standard_rank1'] * 3)
        self.assertEqual(select_span(arm(r)), [0, 5])
        r['conf_verifier'] = [.41, .4, .4]
        self.assertEqual(select_span(arm(r)), [0, 5])
        r['conf_verifier'] = [.41, .405, .405]
        self.assertIn(select_span(arm(r)), r['pred'])

    def test_single_symmetric_exchange_and_rank_check(self):
        # Exchange symmetry for both even and odd option counts
        for p1, p2 in [
            ([0.60, 0.25, 0.10, 0.05], [0.45, 0.35, 0.15, 0.05]),
            ([0.10, 0.20, 0.35, 0.20, 0.15], [0.05, 0.30, 0.30, 0.25, 0.10]),
        ]:
            self.assertEqual(choose(p1, p2), choose(p2, p1))
        # Equal spreads retain combined winner without fallback
        p = [0.50, 0.30, 0.15, 0.05]
        self.assertEqual(choose(p, p), 0)
        # Rank check triggers when the larger-spread pass ranks >= 2 options above combined winner
        p_wide = [0.46, 0.44, 0.09999999, 1e-8]
        p_narrow = [0.15, 0.15, 0.45, 0.25]
        self.assertEqual(choose(p_wide, p_narrow), 0)
        self.assertEqual(choose(p_narrow, p_wide), 0)
        self.assertEqual(predict_row({"id": 1, "a_probs": p_wide, "reversal_mapped_probs": p_narrow}), "A")
        # Invalid probability vector raises ValueError
        with self.assertRaises(ValueError):
            choose([0.5, 0.2], [0.5, 0.5])

    def test_two_order_bridge_four_and_five_choices(self):
        from revision.two_order_example import run_demo
        results = run_demo()
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["record"]["id"], "demo_4choice")
        self.assertEqual(len(results[0]["record"]["a_probs"]), 4)
        self.assertEqual(results[0]["answer"], "B")
        self.assertEqual(results[1]["record"]["id"], "demo_5choice")
        self.assertEqual(len(results[1]["record"]["a_probs"]), 5)
        self.assertEqual(results[1]["answer"], "D")


if __name__ == '__main__':
    unittest.main()
