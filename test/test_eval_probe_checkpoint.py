import unittest

from scripts.eval_probe_checkpoint import normalize_variants


class NormalizeVariantsTest(unittest.TestCase):
    def test_normalize_compact_channel_variation_labels(self):
        self.assertEqual(
            normalize_variants(["raw", "dev3", "ant4", "rand9"]),
            [
                "raw",
                {"devices": [0, 1, 2], "name": "dev3"},
                {"antennas": [0, 1, 2, 3], "name": "ant4"},
                {"random": 9, "name": "rand9"},
            ],
        )

    def test_normalize_preserves_explicit_specs(self):
        spec = {"devices": [0, 2, 4], "name": "dev3"}
        self.assertEqual(normalize_variants(["raw", spec]), ["raw", spec])

    def test_normalize_rejects_unknown_or_invalid_specs(self):
        for bad in ["device3", "rand0", 3, None]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_variants([bad])


if __name__ == "__main__":
    unittest.main()
