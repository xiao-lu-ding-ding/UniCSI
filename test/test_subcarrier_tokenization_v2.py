import unittest

import torch
from torch.utils.data import Dataset

from config.model.csi_pretrain_config import get_csi_pretrain_config
from module.data.channel_variation import ChannelVariationDataset
from module.data.classification_tasks import resolve_classification_task
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V1,
    SUBCARRIER_TOKEN_V2,
    canonicalize_selected_amplitude,
    contiguous_strata,
    infer_frequency_group_ids,
    normalize_subcarrier_token_version,
    select_stratified_subcarriers,
    stratified_seed,
)
from module.models.layers.subcarrier_tokenizer import (
    SubcarrierFrequencyTokenizer,
)


class _ShapeOnlyArray:
    def __init__(self, shape):
        self.shape = shape


class _FourBandDataset:
    paper_frequency_group_count = 4

    def __init__(self):
        self.csi = _ShapeOnlyArray((2, 4, 2048, 10))


class _RawV2TopologyDataset(Dataset):
    chosen_subcarriers = [0, 1, 2]

    def __init__(self):
        self.global_idx = [("source", "sample")]

    def __len__(self):
        return 1

    def __getitem__(self, index):
        rows = torch.arange(12)
        return {
            "csi": torch.stack([rows, rows + 100], dim=-1),
            "subcarrier_coords": rows.to(torch.float32) / 11,
            "chan_geo_id": torch.tensor(
                [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
            ),
            "chan_dev_id": torch.tensor(
                [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
            ),
        }


class SubcarrierSamplingTest(unittest.TestCase):
    def test_versions_are_explicit_and_backward_compatible(self):
        self.assertEqual(
            normalize_subcarrier_token_version(None),
            SUBCARRIER_TOKEN_V1,
        )
        self.assertEqual(
            normalize_subcarrier_token_version("v2"),
            SUBCARRIER_TOKEN_V2,
        )
        with self.assertRaises(ValueError):
            normalize_subcarrier_token_version("latest")

    def test_midpoint_matches_manuscript_strata(self):
        self.assertEqual(
            contiguous_strata(30, 3),
            ((0, 10), (10, 20), (20, 30)),
        )
        selected = select_stratified_subcarriers(
            range(30),
            3,
            mode="midpoint",
        )
        self.assertEqual(selected.storage_indices, (4, 14, 24))
        self.assertAlmostEqual(selected.relative_coordinates[0], 4 / 29)
        self.assertAlmostEqual(selected.relative_coordinates[-1], 24 / 29)
        with self.assertRaisesRegex(ValueError, "native frequency order"):
            select_stratified_subcarriers(
                (0, 2, 1, 3),
                2,
                mode="midpoint",
            )

    def test_random_selection_is_resume_reproducible(self):
        def draw(epoch):
            generator = torch.Generator().manual_seed(
                stratified_seed(42, epoch, 17, 2)
            )
            return select_stratified_subcarriers(
                range(30),
                3,
                mode="random",
                generator=generator,
            ).storage_indices

        self.assertEqual(draw(7), draw(7))
        self.assertNotEqual(draw(7), draw(8))
        for value, (start, end) in zip(draw(7), contiguous_strata(30, 3)):
            self.assertTrue(start <= value < end)

    def test_exposing_selects_k_inside_each_of_four_bands(self):
        candidates = tuple(range(2048))
        groups = infer_frequency_group_ids(_FourBandDataset(), candidates)
        selected = select_stratified_subcarriers(
            candidates,
            3,
            mode="midpoint",
            frequency_group_ids=groups,
        )
        self.assertEqual(len(selected.storage_indices), 12)
        self.assertEqual(
            [selected.frequency_group_ids.count(group) for group in range(4)],
            [3, 3, 3, 3],
        )
        self.assertEqual(
            tuple(dict.fromkeys(selected.frequency_group_ids)),
            (0, 1, 2, 3),
        )

    def test_affine_physical_frequency_has_same_normalized_coordinate(self):
        indices = (0, 10, 20, 29)
        physical_hz = tuple(5.18e9 + index * 312_500 for index in indices)
        by_index = select_stratified_subcarriers(
            indices,
            2,
            mode="midpoint",
        )
        by_frequency = select_stratified_subcarriers(
            indices,
            2,
            mode="midpoint",
            coordinate_values=physical_hz,
        )
        self.assertEqual(by_index.storage_indices, by_frequency.storage_indices)
        torch.testing.assert_close(
            torch.tensor(by_index.relative_coordinates),
            torch.tensor(by_frequency.relative_coordinates),
        )


class RawTopologyTest(unittest.TestCase):
    def test_registered_raw_topology_accounts_for_virtual_bands(self):
        exposing = resolve_classification_task("exposing")
        self.assertEqual(exposing.sources[0].raw_token_topology(), (3, 16))
        self.assertEqual(
            resolve_classification_task("widar3").sources[0].raw_token_topology(),
            (6, 3),
        )

    def test_four_bands_become_virtual_links_before_k_fold(self):
        amplitude = torch.arange(
            2 * 1 * 2 * 12 * 5,
            dtype=torch.float32,
        ).reshape(2, 1, 2, 12, 5)
        coords = tuple(index / 11 for index in range(12))
        rows, row_coords, geo, dev = canonicalize_selected_amplitude(
            amplitude,
            count_per_group=3,
            relative_coordinates=coords,
            frequency_group_count=4,
        )
        self.assertEqual(rows.shape, (48, 5))
        self.assertEqual(row_coords.shape, (48,))
        self.assertEqual(geo.shape, (48,))
        self.assertEqual(dev.shape, (48,))
        self.assertEqual(torch.unique(dev, return_counts=True)[1].tolist(), [24, 24])
        # Every virtual link owns exactly K consecutive rows.
        self.assertTrue(torch.equal(geo.reshape(-1, 3)[:, 0], geo.reshape(-1, 3)[:, 1]))
        self.assertTrue(torch.equal(geo.reshape(-1, 3)[:, 1], geo.reshape(-1, 3)[:, 2]))

    def test_xrfv2_receiver_axis_is_promoted_to_device(self):
        amplitude = torch.zeros(1, 3, 2, 3, 5)
        rows, _, geo, dev = canonicalize_selected_amplitude(
            amplitude,
            count_per_group=3,
            relative_coordinates=(0.1, 0.5, 0.9),
            frequency_group_count=1,
            promote_first_link_axis_to_device=True,
        )
        self.assertEqual(rows.shape, (18, 5))
        self.assertEqual(torch.unique(dev).tolist(), [0, 1, 2])
        self.assertEqual(torch.unique(geo).numel(), 6)

    def test_channel_variation_slices_frequency_coordinates_with_rows(self):
        base = _RawV2TopologyDataset()
        sample = ChannelVariationDataset(
            base,
            [{"devices": [1]}],
        )[0]
        expected_rows = torch.arange(6, 12)
        torch.testing.assert_close(sample["csi"][:, 0], expected_rows)
        torch.testing.assert_close(
            sample["subcarrier_coords"],
            expected_rows.to(torch.float32) / 11,
        )
        self.assertEqual(set(sample["chan_dev_id"].tolist()), {1})


class FrequencyTokenizerTest(unittest.TestCase):
    def test_signal_and_frequency_are_interleaved_per_subcarrier(self):
        tokenizer = SubcarrierFrequencyTokenizer(
            patch_size=2,
            subcarrier_num=3,
            frequency_embed_dim=4,
        )
        signal = torch.arange(2 * 5 * 6, dtype=torch.float32).reshape(2, 5, 6)
        coords = torch.tensor([[0.1, 0.5, 0.9], [0.2, 0.6, 1.0]])
        output = tokenizer(signal, coords)
        self.assertEqual(output.shape, (2, 5, 18))
        structured = output.reshape(2, 5, 3, 6)
        torch.testing.assert_close(
            structured[..., :2],
            signal.reshape(2, 5, 3, 2),
        )
        # phi(r) is constant over temporal patches for a given link/carrier.
        torch.testing.assert_close(
            structured[:, 0, :, 2:],
            structured[:, -1, :, 2:],
        )

    def test_config_separates_encoder_input_from_reconstruction_target(self):
        v2 = get_csi_pretrain_config(
            dataset_name=None,
            batch_size=2,
            initial_norm="LN",
            csi_exp="hla",
            subcarrier_num=3,
            subcarrier_token_version=SUBCARRIER_TOKEN_V2,
            subcarrier_freq_embed_dim=8,
        )
        self.assertEqual(v2["subcarrier_token_version"], SUBCARRIER_TOKEN_V2)
        self.assertEqual(
            v2["encoder_config"]["residual_block_config"]["in_dim"],
            3 * (16 + 8),
        )
        self.assertEqual(v2["recon_head_config"]["out_dim"], 3 * 16)

        v1 = get_csi_pretrain_config(
            dataset_name=None,
            batch_size=2,
            initial_norm="LN",
            csi_exp="hla",
            subcarrier_num=3,
            subcarrier_token_version=SUBCARRIER_TOKEN_V1,
            subcarrier_freq_embed_dim=0,
        )
        self.assertEqual(v1["subcarrier_token_version"], SUBCARRIER_TOKEN_V1)
        self.assertEqual(
            v1["encoder_config"]["residual_block_config"]["in_dim"],
            3 * 16,
        )
        self.assertEqual(v1["recon_head_config"]["out_dim"], 3 * 16)


if __name__ == "__main__":
    unittest.main()
