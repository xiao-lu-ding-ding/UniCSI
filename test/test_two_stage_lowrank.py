import unittest

import torch

# `TwoStageHierarchicalReadout` builds `common_MLP` through the global registry.
# Production imports load heads.py before constructing the model; this focused
# test must trigger the same registration explicitly.
import module.models.layers.heads  # noqa: F401
from module.models.layers.blocks import TwoStageHierarchicalReadout


class TwoStageLowRankInputTest(unittest.TestCase):
    def _head(self, lowrank_input, **kwargs):
        torch.manual_seed(7)
        config = dict(
            class_num=3,
            in_dim=12,
            h_dim=4,
            desc_dim=4,
            id_mode="lowrank",
            id_rank=2,
            num_seeds=2,
            num_heads=1,
            d_kv=4,
            num_layers=1,
            hidden_dim=8,
            dropout=0.0,
            concat_norm_stats=True,
            lowrank_input=lowrank_input,
        )
        config.update(kwargs)
        return TwoStageHierarchicalReadout(**config)

    @staticmethod
    def _batch(requires_grad=False):
        # One sample: device 0 has three links, device 1 has two links.
        data = torch.randn(5, 1, 24, requires_grad=requires_grad)  # mean || std
        group_ids = torch.zeros(5, dtype=torch.long)
        chan_dev_id = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
        norm_stats = torch.randn(5, 2)
        return data, group_ids, chan_dev_id, norm_stats

    def test_projection_source_dimensions_and_output_shape(self):
        projected = self._head("projected")
        full = self._head("full")
        self.assertEqual(projected.lr_V.in_features, 4)
        self.assertEqual(full.lr_V.in_features, 12)

        data, group_ids, chan_dev_id, norm_stats = self._batch()
        logits = full(
            data,
            group_ids=group_ids,
            chan_dev_id=chan_dev_id,
            norm_stats=norm_stats,
        )
        self.assertEqual(tuple(logits.shape), (1, 3))

    def test_zero_initialized_writeback_is_identity_correction(self):
        head = self._head("full").eval()
        self.assertTrue(torch.count_nonzero(head.lr_U.weight) == 0)
        data, group_ids, chan_dev_id, norm_stats = self._batch()

        with torch.no_grad():
            before = head(
                data,
                group_ids=group_ids,
                chan_dev_id=chan_dev_id,
                norm_stats=norm_stats,
            )
            # With U=0, changing the low-rank read/gate branches cannot affect logits.
            head.lr_V.weight.normal_(mean=10.0, std=3.0)
            head.lr_g.weight.normal_(mean=10.0, std=3.0)
            head.lr_g.bias.normal_(mean=10.0, std=3.0)
            after = head(
                data,
                group_ids=group_ids,
                chan_dev_id=chan_dev_id,
                norm_stats=norm_stats,
            )
        torch.testing.assert_close(before, after, rtol=0.0, atol=0.0)

    def test_descriptor_is_detached_but_full_evidence_path_backpropagates(self):
        head = self._head("full").eval()
        with torch.no_grad():
            head.lr_U.weight.fill_(0.1)  # activate conditional correction for this gradient test
        data, group_ids, chan_dev_id, norm_stats = self._batch(requires_grad=True)
        logits = head(
            data,
            group_ids=group_ids,
            chan_dev_id=chan_dev_id,
            norm_stats=norm_stats,
        )
        logits.square().sum().backward()

        mean_grad = data.grad[..., :12]
        std_grad = data.grad[..., 12:]
        self.assertGreater(float(mean_grad.abs().sum()), 0.0)
        # Std participates only in the detached descriptor path.
        torch.testing.assert_close(std_grad, torch.zeros_like(std_grad), rtol=0.0, atol=0.0)

    def test_invalid_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "projected\\|full"):
            self._head("unknown")

    def test_explicit_default_dimensions_preserve_b_bitwise(self):
        implicit = self._head("full").eval()
        explicit = self._head("full", agg_dim=4, post_dim=4).eval()
        self.assertEqual(tuple(implicit.state_dict()), tuple(explicit.state_dict()))
        for name, tensor in implicit.state_dict().items():
            torch.testing.assert_close(tensor, explicit.state_dict()[name], rtol=0.0, atol=0.0)
        data, group_ids, chan_dev_id, norm_stats = self._batch()
        with torch.no_grad():
            out_implicit = implicit(data, group_ids=group_ids, chan_dev_id=chan_dev_id,
                                    norm_stats=norm_stats)
            out_explicit = explicit(data, group_ids=group_ids, chan_dev_id=chan_dev_id,
                                    norm_stats=norm_stats)
        torch.testing.assert_close(out_implicit, out_explicit, rtol=0.0, atol=0.0)

    def test_fullwidth_through_pma_then_shared_post_projection(self):
        head = self._head("full", agg_dim=12, post_dim=4, id_rank=3).eval()
        self.assertIsInstance(head.w_in, torch.nn.Identity)
        self.assertEqual(tuple(head.lr_V.weight.shape), (3, 12))
        self.assertEqual(tuple(head.lr_U.weight.shape), (12, 3))
        self.assertEqual(tuple(head.seeds.shape), (2, 12))
        self.assertEqual(head.post_proj[1].in_features, 12)
        self.assertEqual(head.post_proj[1].out_features, 4)
        self.assertEqual(head.classifier.net[0].in_features, 12)

        data, group_ids, chan_dev_id, norm_stats = self._batch(requires_grad=True)
        logits = head(data, group_ids=group_ids, chan_dev_id=chan_dev_id,
                      norm_stats=norm_stats)
        self.assertEqual(tuple(logits.shape), (1, 3))
        # _pooled_out=[g_bar_post; beta*seed_post]，beta=0 时所有 seed 必须严格为零。
        seed_part = head._pooled_out[:, 4:]
        torch.testing.assert_close(seed_part, torch.zeros_like(seed_part), rtol=0.0, atol=0.0)
        logits.square().sum().backward()
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(data.grad).all())
        self.assertGreater(float(data.grad[..., :12].abs().sum()), 0.0)
        torch.testing.assert_close(data.grad[..., 12:], torch.zeros_like(data.grad[..., 12:]),
                                   rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
