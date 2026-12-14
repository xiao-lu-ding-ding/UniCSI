import math
import os
import tempfile
import unittest
from pathlib import Path

import torch

from core.register import init_register
from core.registries import build_model
from config.model.csi_pretrain_config import get_csi_pretrain_config
from scripts.launch_encoder_ablation_pretrain import VARIANTS, configure_variant_environment


class EncoderAblationPretrainTest(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in (
            "CSI_EXP", "CSI_ATTN", "CSI_LAYER_NUM", "CSI_STAGE", "CSI_SUBCARRIER_NUM",
        )}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _one_variant(self, variant):
        spec = configure_variant_environment(variant)
        init_register()
        config = get_csi_pretrain_config(dataset_name=None, batch_size=1, initial_norm="LN")
        model = build_model(config)
        self.assertEqual(model.fold_S, spec["fold_s"])
        actual = getattr(model.encoder.attn_block_list[0], "channel_attn", None)
        self.assertEqual(None if actual is None else type(actual).__name__, spec["attention"])
        rows = 18 if model.fold_S == 3 else 18
        group_ids = torch.zeros(rows, dtype=torch.long)
        dev_ids = torch.arange(6, dtype=torch.long).repeat_interleave(3)
        result = model(
            inputs=torch.randn(rows, 32),
            labels=torch.zeros(1, dtype=torch.long),
            group_ids=group_ids,
            timestamps=torch.arange(32, dtype=torch.float32).unsqueeze(0),
            dataset_ids=torch.zeros(1, dtype=torch.long),
            chan_dev_id=dev_ids,
        )
        self.assertTrue(torch.isfinite(result["loss"]).item())
        result["loss"].backward()
        grads = [param.grad for param in model.parameters() if param.requires_grad and param.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in grads))

    def test_variant_structure_forward_and_backward(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                self._one_variant(variant)

    def test_structure_environment_does_not_leak(self):
        configure_variant_environment("nofold_k3")
        self.assertEqual(os.environ.get("CSI_ATTN"), "HierarchicalLinkAttention")
        configure_variant_environment("flat")
        self.assertNotIn("CSI_ATTN", os.environ)
        configure_variant_environment("nohla")
        self.assertNotIn("CSI_ATTN", os.environ)


if __name__ == "__main__":
    unittest.main()
