import unittest

from feedback_report import assess_gap, verify_paired_generation


def phases():
    return [{"generated": [[1, 2]], "source_ids": [5], "end_signature": "student",
             "step_losses": [1.0], "per_window": {"d": [2.0]},
             "kl_per_window": {"d": [0.1]}} for _ in range(5)]


class ReplayAuditTests(unittest.TestCase):
    def test_correct_cached_parity_cannot_hide_mismatching_raw_measurements(self):
        fixed, rolling = phases(), phases()
        rolling[0]["kl_per_window"]["d"][0] += 0.02
        parity = {"generated_windows": 1, "max_metric_error": 0.0, "student_probes_identical": True}
        with self.assertRaises(ValueError):
            verify_paired_generation(fixed, rolling, parity)

    def test_equal_completions_are_a_valid_null_outcome(self):
        series = phases()
        parity = {"generated_windows": 1, "max_metric_error": 0.0, "student_probes_identical": True}
        self.assertEqual(verify_paired_generation(series, series, parity), [0] * 5)
        self.assertFalse(assess_gap([0.] * 5)["positive_final_and_slope"])

    def test_phase_one_must_come_from_the_same_student(self):
        series = phases()
        parity = {"generated_windows": 1, "max_metric_error": 0.0, "student_probes_identical": False}
        with self.assertRaises(ValueError):
            verify_paired_generation(series, series, parity)


if __name__ == "__main__":
    unittest.main()
