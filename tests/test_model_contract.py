import unittest

import numpy as np

from model_contract import select_f1_threshold


class ThresholdSelectionTests(unittest.TestCase):
    def test_selects_validation_threshold_and_prefers_higher_threshold_on_tie(self):
        labels = np.array([1, 0, 0, 1])
        probabilities = np.array([0.9, 0.8, 0.7, 0.6])

        threshold = select_f1_threshold(labels, probabilities)

        self.assertEqual(threshold, 0.9)

    def test_rejects_single_class_validation_labels(self):
        with self.assertRaisesRegex(ValueError, "both label classes"):
            select_f1_threshold(
                np.array([0, 0]),
                np.array([0.2, 0.1]),
            )

    def test_rejects_invalid_probabilities(self):
        with self.assertRaisesRegex(ValueError, "finite values"):
            select_f1_threshold(
                np.array([0, 1]),
                np.array([0.2, np.nan]),
            )


if __name__ == "__main__":
    unittest.main()
