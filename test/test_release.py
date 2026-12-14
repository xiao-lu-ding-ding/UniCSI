"""Portable pretraining checks using only the Python standard library."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from module.data import SUBCARRIER_TOKEN_V2
from module.data.device_plus_protocol import PRETRAIN10_KEYS, UNIFIED_SPLIT
from module.data.locations import (
    default_params, get_source_key, get_zarr_data_path, is_derived_key,
)
from runner import PRESETS, build_config
from train import check_data


class ReleaseTest(unittest.TestCase):
    def test_presets_preserve_sources_and_device_partitions(self):
        self.assertEqual(len(PRESETS), 4)
        raw_keys = [get_source_key(key) for key in PRETRAIN10_KEYS]
        self.assertEqual(len(set(raw_keys)), 10)
        for preset in PRESETS:
            with self.subTest(preset=preset), patch.dict(os.environ, RUN="ignored"):
                _, cfg = build_config(preset)
                split, keys = cfg["train_file"]
                self.assertEqual(split, UNIFIED_SPLIT)
                self.assertEqual([get_source_key(k) for k in keys], raw_keys)
                raw = preset.endswith("_subcarrier_v2")
                self.assertTrue(all(is_derived_key(k) != raw for k in keys))
                self.assertEqual(cfg.get("subcarrier_token_version") == SUBCARRIER_TOKEN_V2, raw)
                devices = cfg.get("chosen_devices_by_dataset", {})
                self.assertEqual(len(devices), 5 if "device_plus" in preset else 0)
                self.assertTrue(set(devices).issubset(keys))

    def test_custom_paths_and_missing_store(self):
        with TemporaryDirectory() as directory:
            store = Path(directory) / "custom"
            store.mkdir()
            overrides = json.dumps({"widar3_0": str(store)})
            config = {"train_file": ("split", ["widar3_0"])}
            split = Path(directory) / "split"
            split.mkdir()
            for name in ("0_training_info.json", "train_widar3_0.txt", "val_widar3_0.txt"):
                (split / name).write_text("{}")
            with patch.dict(os.environ, CSI_ZARR_PATH_OVERRIDES_JSON=overrides), \
                    patch.dict(default_params, separate_file_path=directory), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "Missing 1 Zarr"):
                    check_data(config)
                (store / ".zgroup").write_text('{"zarr_format": 2}')
                check_data(config)
                (split / "val_widar3_0.txt").write_text("")
                with self.assertRaisesRegex(SystemExit, "1 split files"):
                    check_data(config)

    def test_relative_override_rejected(self):
        with patch.dict(os.environ, CSI_ZARR_PATH_OVERRIDES_JSON='{"widar3_0":"relative"}'):
            with self.assertRaises(ValueError):
                get_zarr_data_path("widar3_0")


if __name__ == "__main__":
    unittest.main()
