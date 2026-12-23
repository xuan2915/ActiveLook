from revision.frozen import use_third, arm, select_span
from revision.temporal import cue, interval, radius
import unittest

class RevisionTests(unittest.TestCase):
    def test_question(self):
        self.assertTrue(use_third('What color is the sauce?'))
        self.assertFalse(use_third('What happens next?'))
        self.assertFalse(use_third('What happens? 1. color'))
    def test_time(self):
        self.assertEqual(cue('At 1:39?'), ('absolute',99,99))
        self.assertIsNone(interval('At 1:39?',None,30))
        self.assertIsNone(interval('What does the clock show at 1:39?',None,300))
        self.assertAlmostEqual(radius(10,10),8/6)
    def test_rank(self):
        r=dict(pred=[[0,5],[80,92],[81,90]],conf_verifier=[.5,.5,.5],
               duration=120,scale_sources=['standard_rank1']*3)
        self.assertEqual(select_span(arm(r)),[0,5])
        r['conf_verifier']=[.41,.4,.4]
        self.assertEqual(select_span(arm(r)),[0,5])
        r['conf_verifier']=[.41,.405,.405]
        self.assertIn(select_span(arm(r)),r['pred'])
