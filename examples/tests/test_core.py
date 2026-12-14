"""Structural tests for the UniCSI core implementation."""

import unittest

import torch

from unicsi_core import UniCSICore, CoreConfig


def small_config() -> CoreConfig:
    return CoreConfig(
        patch_size=4,
        retained_subcarriers=3,
        frequency_embed_dim=4,
        model_dim=32,
        num_heads=4,
        num_layers=2,
        feedforward_dim=64,
        dropout=0.0,
        mask_ratio=0.3,
        calibration_rank=4,
        descriptor_dim=8,
        num_seeds=3,
        classifier_num_heads=4,
        post_dim=8,
        classifier_hidden_dim=32,
        num_classes=4,
    )


def synthetic_batch() -> dict[str, torch.Tensor]:
    torch.manual_seed(5)
    batch_size, max_links, max_subcarriers, max_time = 2, 5, 12, 24
    amplitude = torch.randn(
        batch_size, max_links, max_subcarriers, max_time
    ).abs()
    link_valid = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )
    device_ids = torch.tensor([[0, 0, 1, 1, 2], [0, 0, 1, -1, -1]])
    subcarrier_valid = torch.zeros(
        batch_size, max_subcarriers, dtype=torch.bool
    )
    subcarrier_valid[0, :12] = True
    subcarrier_valid[1, :9] = True
    time_valid = torch.zeros(
        batch_size, max_links, max_time, dtype=torch.bool
    )
    lengths = [[24, 21, 23, 20, 22], [18, 20, 17, 0, 0]]
    for sample_index, sample_lengths in enumerate(lengths):
        for link_index, length in enumerate(sample_lengths):
            time_valid[sample_index, link_index, :length] = True
    frequency = torch.arange(max_subcarriers).float().expand(batch_size, -1)
    return {
        "amplitude": amplitude,
        "link_valid": link_valid,
        "device_ids": device_ids,
        "subcarrier_valid": subcarrier_valid,
        "time_valid": time_valid,
        "frequency": frequency,
    }


class CoreModelTest(unittest.TestCase):
    def test_pretraining_and_classification_are_finite(self) -> None:
        model = UniCSICore(small_config())
        batch = synthetic_batch()
        generator = torch.Generator().manual_seed(17)
        loss = model.pretraining_loss(**batch, generator=generator)
        self.assertTrue(torch.isfinite(loss))

        model.eval()
        with torch.no_grad():
            logits = model.classify(**batch)
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_link_reordering_does_not_change_logits(self) -> None:
        model = UniCSICore(small_config()).eval()
        batch = synthetic_batch()
        permutation = torch.tensor([3, 0, 4, 1, 2])
        reordered = dict(batch)
        for name in ("amplitude", "link_valid", "device_ids", "time_valid"):
            reordered[name] = batch[name][:, permutation]

        with torch.no_grad():
            original_logits = model.classify(**batch)
            reordered_logits = model.classify(**reordered)
        torch.testing.assert_close(
            original_logits,
            reordered_logits,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_residual_corrections_start_at_zero(self) -> None:
        model = UniCSICore(small_config())
        head = model.classification_head
        self.assertEqual(int(torch.count_nonzero(head.calibration_up.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(head.seed_gates)), 0)


if __name__ == "__main__":
    unittest.main()
