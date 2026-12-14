"""Integration checks for the canonical classification data contract.

Set ``CSI_TEST_REAL_DATA=1`` on a machine that hosts the registered zarr stores.
The normal unit-test suite skips these data-dependent checks.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import zarr

from core.register import init_register
from core.registries import build_dataset
from module.data.classification_tasks import (
    benchmark_classification_tasks,
    resolve_classification_task,
)
from module.data.data_utils import DatasetUtils, infer_one_based_num_classes
from module.data.derived_zarr_dataset import DerivedZarrDataset
from module.pipeline import Pipeline
from module.datasets_info import (
    ZARR_DATA_PATH,
    default_params,
    get_derived_zarr_path,
)


REAL_DATA = os.environ.get("CSI_TEST_REAL_DATA") == "1"


@unittest.skipUnless(REAL_DATA, "requires registered real zarr stores")
class ClassificationDataContractIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_register()

    def test_heldout_raw_loaders_return_valid_classification_samples(self):
        expected_classes = {
            "ntufi_har_0": 6,
            "csida_0": 6,
            "war_0": 7,
            "wiar_0": 16,
            "wifitad_0": 7,
            "signfi_0": 276,
            "signfi_1": 276,
            "mmfi_0": 27,
        }
        machine = default_params["machine"]
        for source_key, num_classes in expected_classes.items():
            with self.subTest(source_key=source_key):
                config = {
                    "name": source_key,
                    "data_list": [],
                    "subcarrier_num": 3,
                    "label_offset": -1,
                }
                if source_key == "wifitad_0":
                    config["unit"] = "segment"
                dataset = build_dataset(config)
                sample_name = str(next(iter(dataset.name_to_idx)))
                sample = dataset.get_sample(sample_name)
                self.assertGreater(sample["csi"].shape[-1], 0)
                self.assertTrue(np.isfinite(int(sample["label"])))
                self.assertGreaterEqual(int(sample["label"]), 0)
                self.assertLess(int(sample["label"]), num_classes)

    def test_war_segment_view_removes_idle_context_and_inherits_label(self):
        recording_ds = build_dataset(
            {
                "name": "war_0",
                "data_list": [],
                "subcarrier_num": 3,
                "label_offset": -1,
                "unit": "recording",
            }
        )
        segment_ds = build_dataset(
            {
                "name": "war_0",
                "data_list": [],
                "subcarrier_num": 3,
                "label_offset": -1,
                "unit": "segment",
            }
        )
        segment_name = next(iter(segment_ds.name_to_idx))
        recording_name = segment_name.partition("#")[0]
        recording = recording_ds.get_sample(recording_name)
        segment = segment_ds.get_sample(segment_name)
        self.assertEqual(int(recording["label"]), int(segment["label"]))
        self.assertLess(segment["csi"].shape[-1], recording["csi"].shape[-1])
        self.assertEqual(segment["csi"].shape[-1], segment["timestamp"].shape[-1])

    def test_wifitad_segment_view_uses_all_annotations(self):
        recording_ds = build_dataset(
            {
                "name": "wifitad_0",
                "data_list": [],
                "subcarrier_num": 3,
                "label_offset": -1,
                "unit": "recording",
            }
        )
        segment_ds = build_dataset(
            {
                "name": "wifitad_0",
                "data_list": [],
                "subcarrier_num": 3,
                "label_offset": -1,
                "unit": "segment",
            }
        )
        self.assertEqual(len(recording_ds.name_to_idx), 553)
        self.assertEqual(len(segment_ds.name_to_idx), 2114)
        segment_name = next(iter(segment_ds.name_to_idx))
        recording_name = segment_name.partition("#")[0]
        recording = recording_ds.get_sample(recording_name)
        segment = segment_ds.get_sample(segment_name)
        self.assertEqual(int(recording["label"]), -1)
        self.assertGreaterEqual(int(segment["label"]), 0)
        self.assertLess(int(segment["label"]), 7)
        self.assertLess(segment["csi"].shape[-1], recording["csi"].shape[-1])

    def test_derived_loader_selects_within_store_native_subcarriers(self):
        path = get_derived_zarr_path("csida_0_amp_f16_sub3_v1")
        dataset = DerivedZarrDataset(path, chosen_subcarrier_num=3)
        self.assertEqual(dataset.stored_subcarrier_indices, [0, 56, 113])
        self.assertEqual(dataset._chosen_sub_local, [0, 1, 2])
        sample = dataset.get_sample(str(dataset.sample_names[0]))
        self.assertEqual(sample["csi"].shape[0], 9)

    def test_signfi_shared_layout_is_276_classes_not_552(self):
        task = resolve_classification_task("signfi276")
        split = os.environ.get("CSI_TEST_SPLIT")
        if not split:
            self.skipTest("CSI_TEST_SPLIT is required")
        shared = DatasetUtils((split, list(task.dataset_keys()))).get_dataset(
            "train",
            subcarrier_num=3,
            max_clip_time=None,
            classification_layout=task.classification_layout(),
        )
        ranges = list(shared.dataset_label_ranges.values())
        self.assertEqual(ranges, [(0, 276), (0, 276)])
        self.assertEqual(set(shared.dataset_label_spaces.values()), {"signfi.word276"})

        legacy = DatasetUtils((split, list(task.dataset_keys()))).get_dataset(
            "train",
            subcarrier_num=3,
            max_clip_time=None,
        )
        self.assertEqual(
            list(legacy.dataset_label_ranges.values()),
            [(0, 276), (276, 276)],
        )

    def test_every_benchmark_task_loads_from_the_canonical_split(self):
        split = os.environ.get("CSI_TEST_CLASSIFICATION_SPLIT")
        if not split:
            self.skipTest("CSI_TEST_CLASSIFICATION_SPLIT is required")
        for task in benchmark_classification_tasks():
            with self.subTest(task=task.name):
                dataset = DatasetUtils((split, list(task.dataset_keys()))).get_dataset(
                    "train",
                    subcarrier_num=3,
                    classification_layout=task.classification_layout(),
                )
                self.assertGreater(len(dataset), 0)
                unique_ranges = set(dataset.dataset_label_ranges.values())
                self.assertEqual(
                    sum(num_classes for _, num_classes in unique_ranges),
                    task.num_classes,
                )
                sample = dataset[0]
                self.assertGreaterEqual(int(sample["label"]), 0)
                self.assertLess(int(sample["label"]), task.num_classes)


class SharedLabelProbeMetadataTest(unittest.TestCase):
    def test_numeric_string_labels_use_numeric_not_lexicographic_max(self):
        labels = np.asarray([str(value) for value in range(1, 56)], dtype=object)
        self.assertEqual(infer_one_based_num_classes(labels), 55)

    def test_nonconsecutive_one_based_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "consecutive 1-based"):
            infer_one_based_num_classes(np.asarray(["1", "3"], dtype=object))

    def test_pipeline_builds_one_276_class_head_for_two_physical_sources(self):
        class FakeDataset:
            dataset_id_by_source = {"signfi_0": 0, "signfi_1": 1}
            dataset_label_ranges = {
                "signfi_0_amp_f16_sub3_v1": (0, 276),
                "signfi_1_amp_f16_sub3_v1": (0, 276),
            }
            dataset_label_spaces = {
                "signfi_0_amp_f16_sub3_v1": "signfi.word276",
                "signfi_1_amp_f16_sub3_v1": "signfi.word276",
            }

        class FakeModel:
            probe_head_template = {"name": "fake_head"}

            def set_probes(self, heads, metas):
                self.heads = heads
                self.metas = metas

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.config = {
            "downstream": [{
                "name": "sign",
                "datasets": ["signfi_0", "signfi_1"],
                "lr": 1e-3,
                "start_step": 0,
            }]
        }
        pipeline.model = FakeModel()
        pipeline._is_main_process = lambda: True
        with tempfile.TemporaryDirectory() as output_dir:
            pipeline.output_dir = output_dir
            with mock.patch(
                "module.pipeline.build_model",
                side_effect=lambda config: config,
            ):
                specs = pipeline._setup_probes(FakeDataset())

        self.assertEqual(specs[0]["num_classes"], 276)
        self.assertEqual(pipeline.model.heads[0]["class_num"], 276)
        meta = pipeline.model.metas[0]
        self.assertEqual(meta["dsids"].tolist(), [0, 1])
        self.assertEqual(meta["g2l"].tolist(), list(range(276)))


if __name__ == "__main__":
    unittest.main()
