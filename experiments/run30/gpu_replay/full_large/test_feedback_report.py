import unittest

try:
    from feedback_report import assess_gap
except ImportError:
    assess_gap = None


class GapTests(unittest.TestCase):
    def test_dip_does_not_count_as_strict_monotonicity(self):
        self.assertIsNotNone(assess_gap)
        a = assess_gap([0,.02,.01,.03,.04])
        self.assertGreater(a["slope"],0)
        self.assertTrue(a["positive_final_and_slope"])
        self.assertFalse(a["strictly_increasing"])

    def test_negative_endpoint_is_not_evidence_of_harm(self):
        self.assertIsNotNone(assess_gap)
        self.assertFalse(assess_gap([0,.01,-.02,-.01,-.04])["positive_final_and_slope"])

if __name__=="__main__": unittest.main()
