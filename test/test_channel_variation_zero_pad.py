import unittest

import torch
from torch.utils.data import Dataset

from module.data.channel_variation import ChannelVariationDataset


class _WidarLikeDataset(Dataset):
    dataset_name = "widar3"
    chosen_devices = None
    chosen_antennas = None
    chosen_subcarriers = (0, 1)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        rows = 6 * 3 * 2
        return {
            "csi": torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4) + 1,
            "chan_geo_id": torch.arange(rows),
            "chan_dev_id": torch.arange(rows) // (3 * 2),
        }


class ChannelVariationZeroPadTest(unittest.TestCase):
    def test_zero_devices_preserves_shape_and_identity_slots(self):
        base = _WidarLikeDataset()
        wrapped = ChannelVariationDataset(
            base,
            [{"zero_devices": [1, 2], "name": "device_minus"}],
        )
        raw = base[0]
        sample = wrapped[0]

        self.assertEqual(sample["csi"].shape, raw["csi"].shape)
        self.assertTrue(torch.equal(sample["chan_geo_id"], raw["chan_geo_id"]))
        self.assertTrue(torch.equal(sample["chan_dev_id"], raw["chan_dev_id"]))
        self.assertTrue(torch.equal(sample["csi"][:6], raw["csi"][:6]))
        self.assertTrue(torch.equal(sample["csi"][6:18], torch.zeros_like(sample["csi"][6:18])))
        self.assertTrue(torch.equal(sample["csi"][18:], raw["csi"][18:]))

    def test_zero_da_index_preserves_width(self):
        base = _WidarLikeDataset()
        sample = ChannelVariationDataset(base, [{"zero_da_index": [0, 17]}])[0]
        self.assertEqual(sample["csi"].shape[0], 36)
        self.assertTrue(torch.equal(sample["csi"][0:2], torch.zeros_like(sample["csi"][0:2])))
        self.assertTrue(torch.equal(sample["csi"][34:36], torch.zeros_like(sample["csi"][34:36])))

    def test_invalid_zero_device_fails(self):
        wrapped = ChannelVariationDataset(_WidarLikeDataset(), [{"zero_devices": [6]}])
        with self.assertRaisesRegex(ValueError, "zero_devices"):
            wrapped[0]


if __name__ == "__main__":
    unittest.main()
