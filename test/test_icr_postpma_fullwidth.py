import os
import unittest
from unittest.mock import patch

import torch

from config.model.csi_pretrain_config import get_csi_pretrain_config
import module.models.layers.heads  # noqa: F401 - register common_MLP
from module.models.layers.blocks import DynamicHierarchicalClassificationHead


class ICRPostPMAFullwidthTest(unittest.TestCase):
    def _head(self, **overrides):
        torch.manual_seed(17)
        config = dict(
            class_num=3,
            in_dim=12,
            subcarrier_num=1,
            sub_embed_dim=4,
            sub_kernel=1,
            sub_pool_k=1,
            num_seeds=2,
            num_heads=1,
            d_kv=4,
            num_layers=1,
            num_sab_layers=0,
            hidden_dim=8,
            dropout=0.0,
            pool="flatten",
            concat_norm_stats=True,
            chan_id=True,
            id_mode="lowrank",
            id_rank=2,
            id_src="content",
            id_coord_dim=3,
        )
        config.update(overrides)
        return DynamicHierarchicalClassificationHead(**config)

    @staticmethod
    def _batch(requires_grad=False):
        data = torch.randn(5, 2, 12, requires_grad=requires_grad)
        group_ids = torch.zeros(5, dtype=torch.long)
        norm_stats = torch.randn(5, 2)
        return data, group_ids, norm_stats

    def test_explicit_default_dimensions_preserve_old_icr_bitwise(self):
        implicit = self._head().eval()
        explicit = self._head(
            agg_dim=4, post_dim=4, identity_single_subcarrier=False
        ).eval()
        self.assertEqual(tuple(implicit.state_dict()), tuple(explicit.state_dict()))
        for name, value in implicit.state_dict().items():
            torch.testing.assert_close(value, explicit.state_dict()[name], rtol=0.0, atol=0.0)
        data, group_ids, norm_stats = self._batch()
        with torch.no_grad():
            a = implicit(data, group_ids=group_ids, norm_stats=norm_stats)
            b = explicit(data, group_ids=group_ids, norm_stats=norm_stats)
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)

    def test_fullwidth_tokens_reach_pma_before_post_projection(self):
        head = self._head(
            agg_dim=12,
            post_dim=4,
            identity_single_subcarrier=True,
            id_rank=3,
        ).eval()
        self.assertTrue(head.identity_pair_input)
        self.assertIsInstance(head.sub_conv, torch.nn.Identity)
        self.assertEqual(tuple(head.lr_V.weight.shape), (3, 12))
        self.assertEqual(tuple(head.lr_U.weight.shape), (12, 3))
        self.assertEqual(tuple(head.seeds.shape), (2, 12))
        self.assertEqual((head.post_proj.in_features, head.post_proj.out_features), (12, 4))
        self.assertEqual(head.classifier.net[0].in_features, 8)

        captured = {}
        hook = head.id_mlp.register_forward_hook(
            lambda _module, _inputs, output: captured.setdefault("descriptor", output)
        )
        data, group_ids, norm_stats = self._batch(requires_grad=True)
        logits = head(data, group_ids=group_ids, norm_stats=norm_stats)
        hook.remove()
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertEqual(tuple(head._pooled_out.shape), (1, 8))
        descriptor_grad = torch.autograd.grad(
            captured["descriptor"].sum(), data, allow_unused=True, retain_graph=True
        )[0]
        self.assertIsNone(descriptor_grad)
        logits.square().sum().backward()
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(data.grad).all())
        self.assertGreater(float(data.grad.abs().sum()), 0.0)

    def test_identity_path_rejects_incompatible_shape(self):
        with self.assertRaisesRegex(ValueError, "仅支持"):
            self._head(agg_dim=8, post_dim=4, identity_single_subcarrier=True)

    def test_stable_readout_has_flat_mean_path_and_zero_gated_seeds(self):
        head = self._head(
            agg_dim=12,
            post_dim=4,
            identity_single_subcarrier=True,
            id_rank=3,
            stable_mean_path=True,
        ).eval()
        self.assertTrue(head.stable_mean_path)
        self.assertIsInstance(head.post_proj, torch.nn.Sequential)
        self.assertIsInstance(head.post_proj[0], torch.nn.LayerNorm)
        self.assertEqual((head.post_proj[1].in_features, head.post_proj[1].out_features), (12, 4))
        torch.testing.assert_close(head.betas, torch.zeros_like(head.betas), rtol=0.0, atol=0.0)
        self.assertEqual(head.classifier.net[0].in_features, 12)  # (mean + 2 seeds) * post4

        data = torch.randn(5, 2, 12, requires_grad=True)
        group_ids = torch.tensor([0, 0, 1, 1, 1])
        norm_stats = torch.randn(5, 2)
        logits = head(data, group_ids=group_ids, norm_stats=norm_stats)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertEqual(tuple(head._pooled_out.shape), (2, 12))
        self.assertGreater(float(head._pooled_out[:, :4].abs().sum()), 0.0)
        torch.testing.assert_close(
            head._pooled_out[:, 4:], torch.zeros_like(head._pooled_out[:, 4:]), rtol=0.0, atol=0.0
        )
        logits.square().sum().backward()
        self.assertTrue(torch.isfinite(data.grad).all())
        self.assertGreater(float(data.grad.abs().sum()), 0.0)
        self.assertIsNotNone(head.betas.grad)
        self.assertGreater(float(head.betas.grad.abs().sum()), 0.0)

    def test_stable_readout_remains_link_permutation_invariant(self):
        head = self._head(
            agg_dim=12,
            post_dim=4,
            identity_single_subcarrier=True,
            id_rank=3,
            stable_mean_path=True,
        ).eval()
        data = torch.randn(5, 2, 12)
        group_ids = torch.tensor([0, 0, 1, 1, 1])
        norm_stats = torch.randn(5, 2)
        permutation = torch.tensor([1, 0, 4, 2, 3])
        with torch.no_grad():
            expected = head(data, group_ids=group_ids, norm_stats=norm_stats)
            actual = head(
                data[permutation],
                group_ids=group_ids[permutation],
                norm_stats=norm_stats[permutation],
            )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_stable_readout_rejects_nonflatten_pool(self):
        with self.assertRaisesRegex(ValueError, "flatten"):
            self._head(stable_mean_path=True, pool="mean")

    def test_v11_version_selector_expands_to_exact_structure(self):
        with patch.dict(
            os.environ,
            {"CSI_HEAD_VERSION": "v1.1", "CSI_EXP": "hla"},
            clear=True,
        ):
            cfg = get_csi_pretrain_config(
                dataset_name="unused", batch_size=2, initial_norm="LN"
            )
        head = cfg["probe_head_template"]
        self.assertEqual(head["name"], "dynamic_channel_hierarchical_head")
        self.assertEqual(head["agg_dim"], 768)
        self.assertEqual(head["post_dim"], 64)
        self.assertEqual(head["id_rank"], 64)
        self.assertEqual(head["id_src"], "content")
        self.assertEqual(head["id_mode"], "lowrank")
        self.assertTrue(head["identity_single_subcarrier"])
        self.assertTrue(head["stable_mean_path"])

    def test_v11_version_selector_rejects_conflicting_dimensions(self):
        with patch.dict(
            os.environ,
            {
                "CSI_HEAD_VERSION": "v1.1",
                "CSI_EXP": "hla",
                "CSI_PMA_ID_RANK": "8",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "CSI_PMA_ID_RANK=64"):
                get_csi_pretrain_config(
                    dataset_name="unused", batch_size=2, initial_norm="LN"
                )


if __name__ == "__main__":
    unittest.main()
