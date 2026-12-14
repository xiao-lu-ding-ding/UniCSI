import unittest

import torch
from torch.utils.data import Dataset

from module.data.channel_variation import ChannelVariationDataset, DynamicChannelVariationDataset


class _FakeWidar(Dataset):
    dataset_name = "widar3"
    chosen_subcarriers = [0, 1, 2]
    chosen_devices = None
    chosen_antennas = None

    def __init__(self, n=512):
        self.n = n
        self.lengths = [2] * n
        self.global_idx = [("widar3_0", str(i)) for i in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        row = torch.arange(54, dtype=torch.long)
        return {
            "csi": torch.stack((row, torch.full_like(row, index)), dim=1),
            "chan_geo_id": row.clone(),
            "chan_dev_id": torch.repeat_interleave(torch.arange(6), 9),
            "label": torch.tensor(index % 6),
        }


class DynamicChannelVariationTest(unittest.TestCase):
    def test_length_is_base_length_and_static_default_still_expands(self):
        base = _FakeWidar(17)
        dynamic = DynamicChannelVariationDataset(base, [12, 9, 6], seed=42)
        static = ChannelVariationDataset(base, ["raw", {"random": 12}, {"random": 9}, {"random": 6}], seed=42)
        self.assertEqual(len(dynamic), 17)
        self.assertEqual(len(static), 68)

    def test_same_seed_epoch_sample_is_deterministic(self):
        a = DynamicChannelVariationDataset(_FakeWidar(32), [12, 9, 6], seed=42)
        b = DynamicChannelVariationDataset(_FakeWidar(32), [12, 9, 6], seed=42)
        a.set_epoch(7)
        b.set_epoch(7)
        for i in range(32):
            self.assertTrue(torch.equal(a[i]["csi"], b[i]["csi"]))

    def test_epoch_changes_masks_and_resume_epoch_reproduces(self):
        base = _FakeWidar(64)
        ds = DynamicChannelVariationDataset(base, [12, 9, 6], raw_probability=0.0, seed=42)
        ds.set_epoch(11)
        sig11 = [tuple(ds[i]["chan_geo_id"].tolist()) for i in range(64)]
        ds.set_epoch(12)
        sig12 = [tuple(ds[i]["chan_geo_id"].tolist()) for i in range(64)]
        self.assertTrue(any(a != b for a, b in zip(sig11, sig12)))
        resumed = DynamicChannelVariationDataset(base, [12, 9, 6], raw_probability=0.0, seed=42, initial_epoch=12)
        self.assertEqual(sig12, [tuple(resumed[i]["chan_geo_id"].tolist()) for i in range(64)])

    def test_probability_and_keep_counts(self):
        ds = DynamicChannelVariationDataset(_FakeWidar(4000), [12, 9, 6], raw_probability=0.5, seed=42)
        counts = {}
        for i in range(len(ds)):
            links = ds[i]["csi"].shape[0] // 3
            counts[links] = counts.get(links, 0) + 1
        self.assertEqual(set(counts), {18, 12, 9, 6})
        self.assertLess(abs(counts[18] / len(ds) - 0.5), 0.04)
        for k in (12, 9, 6):
            self.assertLess(abs(counts[k] / len(ds) - (1 / 6)), 0.035)

    def test_channel_ids_follow_exact_same_rows(self):
        ds = DynamicChannelVariationDataset(_FakeWidar(128), [12, 9, 6], raw_probability=0.0, seed=42)
        for i in range(128):
            sample = ds[i]
            rows = sample["csi"][:, 0]
            self.assertTrue(torch.equal(rows, sample["chan_geo_id"]))
            self.assertTrue(torch.equal(rows // 9, sample["chan_dev_id"]))
            self.assertIn(rows.numel() // 3, (12, 9, 6))

    def test_coverage_constrained_mode_keeps_every_device(self):
        ds = DynamicChannelVariationDataset(
            _FakeWidar(256),
            [12, 9, 6],
            raw_probability=0.0,
            seed=42,
            ensure_all_devices=True,
        )
        for epoch in (0, 1, 7):
            ds.set_epoch(epoch)
            for i in range(len(ds)):
                sample = ds[i]
                self.assertEqual(
                    set(sample["chan_dev_id"].tolist()),
                    set(range(6)),
                )
                self.assertIn(sample["csi"].shape[0] // 3, (12, 9, 6))
                self.assertTrue(torch.equal(sample["csi"][:, 0], sample["chan_geo_id"]))

    def test_coverage_constrained_mode_rejects_too_few_links(self):
        ds = DynamicChannelVariationDataset(
            _FakeWidar(1),
            [5],
            raw_probability=0.0,
            seed=42,
            ensure_all_devices=True,
        )
        with self.assertRaisesRegex(ValueError, "覆盖全部 6 个 device"):
            _ = ds[0]


if __name__ == "__main__":
    unittest.main()
