import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from module.data.device_plus_protocol import (
    DEVICE_PARTITIONS,
    HELD_OUT_PRETRAIN_KEYS,
    PRETRAIN10_KEYS,
    XRFV2_DEVICE_NAMES,
    pretrain_source_devices_by_dataset,
    validate_device_plus_protocol,
)


HAS_TORCH_ZARR = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("zarr") is not None
)


class DevicePlusProtocolTest(unittest.TestCase):
    def test_frozen_protocol_is_valid(self):
        validate_device_plus_protocol()
        self.assertEqual(len(PRETRAIN10_KEYS), 10)
        self.assertFalse(set(PRETRAIN10_KEYS) & set(HELD_OUT_PRETRAIN_KEYS))
        self.assertEqual(
            pretrain_source_devices_by_dataset()[
                "widar3_0_amp_f16_sub3_ts200_v1"
            ],
            (0, 3, 4, 5),
        )

    def test_xrfv2_is_three_receivers(self):
        partition = DEVICE_PARTITIONS["xrfv2_0"]
        self.assertEqual(partition.device_names, XRFV2_DEVICE_NAMES)
        self.assertEqual(partition.source_names, ("receiver_1", "receiver_2"))
        self.assertEqual(partition.new_names, ("receiver_3",))

    def test_campaign_manifest_matches_protocol(self):
        path = Path("scripts/campaign_specs/device_plus_pretrain_20260725.json")
        with path.open("r", encoding="utf-8") as handle:
            spec = json.load(handle)
        self.assertEqual(tuple(spec["pretrain_keys"]), PRETRAIN10_KEYS)
        self.assertEqual(tuple(spec["held_out_from_ssl"]), HELD_OUT_PRETRAIN_KEYS)
        self.assertEqual(
            {
                key: tuple(value)
                for key, value in spec["pretrain_source_devices_by_dataset"].items()
            },
            pretrain_source_devices_by_dataset(),
        )

    @unittest.skipUnless(HAS_TORCH_ZARR, "torch and zarr are required")
    def test_device_axis_override_selects_complete_receivers(self):
        import numpy as np
        import zarr

        from module.data.derived_zarr_dataset import DerivedZarrDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = zarr.open_group(tmp, mode="w")
            # D=3 receivers, A=3 antenna links, S=3 subcarriers, T=2.
            values = np.arange(27 * 2, dtype=np.float32).reshape(27, 2)
            root.create_dataset("amplitude", data=values.reshape(-1))
            root.create_dataset("amplitude_offset", data=np.array([0, 54]))
            root.create_dataset("timestamp", data=np.array([0.0, 1.0], dtype=np.float32))
            root.create_dataset("timestamp_offset", data=np.array([0, 2]))
            root.create_dataset("channel_count", data=np.array([27]))
            root.create_dataset("time_len", data=np.array([2]))
            root.create_dataset("label", data=np.array([1]))
            root.create_dataset("sample_names", data=np.array(["sample"], dtype="U6"))
            root.attrs["devices"] = ["wifi"]
            root.attrs["subcarrier_indices"] = [0, 1, 2]
            root.attrs["num_samples"] = 1

            dataset = DerivedZarrDataset(
                tmp,
                chosen_devices=[0, 2],
                device_names_override=XRFV2_DEVICE_NAMES,
            )
            sample = dataset.get_sample("sample")
            expected = np.concatenate([values[:9], values[18:27]], axis=0)
            np.testing.assert_array_equal(sample["csi"].numpy(), expected)
            self.assertEqual(dataset.num_antennas, 3)

    @unittest.skipUnless(HAS_TORCH_ZARR, "torch and zarr are required")
    def test_geometry_ignores_only_unreferenced_legacy_samples(self):
        import numpy as np
        import zarr

        from module.data.derived_zarr_dataset import DerivedZarrDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = zarr.open_group(tmp, mode="w")
            # D=3, A=3, S=3 for the referenced sample.  The legacy sample has
            # only D=2 worth of rows and must remain fatal if a split uses it.
            valid = np.arange(27 * 2, dtype=np.float32).reshape(27, 2)
            legacy = np.arange(18 * 2, dtype=np.float32).reshape(18, 2)
            values = np.concatenate([valid.reshape(-1), legacy.reshape(-1)])
            root.create_dataset("amplitude", data=values)
            root.create_dataset("amplitude_offset", data=np.array([0, 54, 90]))
            root.create_dataset(
                "timestamp", data=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
            )
            root.create_dataset("timestamp_offset", data=np.array([0, 2, 4]))
            root.create_dataset("channel_count", data=np.array([27, 18]))
            root.create_dataset("time_len", data=np.array([2, 2]))
            root.create_dataset("label", data=np.array([1, 1]))
            root.create_dataset(
                "sample_names", data=np.array(["valid", "legacy"], dtype="U6")
            )
            root.attrs["devices"] = ["r1", "r2", "r3"]
            root.attrs["subcarrier_indices"] = [0, 1, 2]
            root.attrs["num_samples"] = 2

            dataset = DerivedZarrDataset(
                tmp,
                geometry_sample_names=["valid"],
            )
            self.assertEqual(dataset.num_antennas, 3)
            np.testing.assert_array_equal(
                dataset.get_sample("valid")["csi"].numpy(), valid
            )

            with self.assertRaisesRegex(ValueError, "inconsistent antenna count"):
                DerivedZarrDataset(
                    tmp,
                    geometry_sample_names=["valid", "legacy"],
                )

            with self.assertRaisesRegex(ValueError, "absent"):
                DerivedZarrDataset(
                    tmp,
                    geometry_sample_names=["missing"],
                )


if __name__ == "__main__":
    unittest.main()
