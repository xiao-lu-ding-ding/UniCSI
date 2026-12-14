import unittest

from module.data.classification_tasks import (
    ClassificationTaskError,
    benchmark_classification_tasks,
    resolve_classification_task,
)


class ClassificationTaskRegistryTest(unittest.TestCase):
    def test_legacy_source_alias_resolves_without_changing_single_source_task(self):
        task = resolve_classification_task("widar3_0")
        self.assertEqual(task.name, "widar3")
        self.assertEqual(task.source_keys, ("widar3_0",))
        self.assertEqual(
            task.dataset_keys(),
            ("widar3_0_amp_f16_sub3_ts200_v1",),
        )
        self.assertEqual(task.num_classes, 9)

    def test_signfi_dl_ul_share_one_276_class_label_space(self):
        task = resolve_classification_task("signfi01")
        keys = task.dataset_keys()
        layout = task.classification_layout(dataset_keys=keys)
        self.assertEqual(task.source_keys, ("signfi_0", "signfi_1"))
        self.assertEqual(task.num_classes, 276)
        self.assertEqual(
            {entry["label_space"] for entry in layout.values()},
            {"signfi.word276"},
        )
        self.assertEqual(
            {entry["num_classes"] for entry in layout.values()},
            {276},
        )

    def test_raw_representation_uses_source_keys_and_shared_label_space(self):
        task = resolve_classification_task("signfi01")
        self.assertEqual(task.dataset_keys("raw"), ("signfi_0", "signfi_1"))
        layout = task.classification_layout("raw")
        self.assertEqual(set(layout), {"signfi_0", "signfi_1"})
        self.assertEqual(
            {entry["label_space"] for entry in layout.values()},
            {"signfi.word276"},
        )

    def test_raw_token_topology_includes_frequency_virtual_links(self):
        self.assertEqual(
            resolve_classification_task("widar3").sources[0].raw_token_topology(),
            (6, 3),
        )
        self.assertEqual(
            resolve_classification_task("exposing").sources[0].raw_token_topology(),
            (3, 16),
        )

    def test_signfi2_is_explicitly_excluded_from_classification(self):
        with self.assertRaisesRegex(ClassificationTaskError, "excluded"):
            resolve_classification_task("signfi_2")

    def test_segment_tasks_use_classification_derived_views(self):
        xrf = resolve_classification_task("xrfv2_0")
        war = resolve_classification_task("war_0")
        wifitad = resolve_classification_task("wifitad_0")
        self.assertEqual(xrf.sample_unit, "segment")
        self.assertEqual(war.sample_unit, "segment")
        self.assertEqual(wifitad.sample_unit, "segment")
        self.assertIn("_seg_", xrf.dataset_keys()[0])
        self.assertIn("_seg_", war.dataset_keys()[0])
        self.assertIn("_seg_", wifitad.dataset_keys()[0])
        self.assertEqual(xrf.split_policy, "recording_to_segment")
        self.assertEqual(war.split_policy, "recording_to_segment")
        self.assertEqual(wifitad.split_policy, "recording_to_segment")
        self.assertEqual(
            xrf.classification_layout()["xrfv2_0_amp_f16_sub3_seg_v1"]["split_key"],
            "xrfv2_0__segment",
        )
        self.assertEqual(
            war.classification_layout()["war_0_amp_f16_sub3_seg_v1"]["split_key"],
            "war_0__segment",
        )
        self.assertEqual(
            wifitad.classification_layout()["wifitad_0_amp_f16_sub3_seg_v1"]["split_key"],
            "wifitad_0__segment",
        )
        for task, key in (
            (xrf, "xrfv2_0"),
            (war, "war_0"),
            (wifitad, "wifitad_0"),
        ):
            self.assertEqual(
                task.classification_layout("raw")[key]["loader_kwargs"],
                {"unit": "segment"},
            )

    def test_noncanonical_store_override_is_rejected_by_default(self):
        task = resolve_classification_task("war")
        with self.assertRaisesRegex(ClassificationTaskError, "canonical"):
            task.classification_layout(
                dataset_keys=("war_0_amp_f16_sub3_v1",),
            )

    def test_wifitad_uses_the_seven_class_segment_view(self):
        task = resolve_classification_task("wifitad_0")
        self.assertEqual(task.num_classes, 7)
        self.assertEqual(task.max_clip_time, 3000)
        self.assertEqual(task.source_keys, ("wifitad_0",))
        self.assertEqual(
            task.dataset_keys(),
            ("wifitad_0_amp_f16_sub3_seg_v1",),
        )

    def test_benchmark_set_uses_combined_signfi_only(self):
        names = {task.name for task in benchmark_classification_tasks()}
        self.assertIn("signfi276", names)
        self.assertNotIn("signfi150", names)
        self.assertNotIn("signfi_dl", names)
        self.assertNotIn("signfi_ul", names)
        self.assertIn("wifitad", names)

if __name__ == "__main__":
    unittest.main()
