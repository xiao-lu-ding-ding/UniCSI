import unittest

from module.metrics import classification_metrics_from_confusion


class DevicePlusDownstreamEvalTest(unittest.TestCase):
    def test_macro_f1_formula_for_full_label_set(self):
        # Class 2 has no support and must still be represented in the frozen
        # three-class label space, yielding macro-F1=(2/3 + 2/3 + 0)/3.
        metrics = classification_metrics_from_confusion([[2, 1, 0], [1, 2, 0], [0, 0, 0]])
        self.assertEqual(metrics["correct"], 4)
        self.assertEqual(metrics["total"], 6)
        self.assertAlmostEqual(metrics["accuracy"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["macro_f1"], 4.0 / 9.0)

    def test_rejects_non_square_confusion(self):
        with self.assertRaises(ValueError):
            classification_metrics_from_confusion([[1, 0], [0]])


if __name__ == "__main__":
    unittest.main()
