import unittest

import torch
from torch import nn

from module.models.base import BaseModel


class _ProbeModel(BaseModel):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(4, 4),
            nn.Dropout(p=0.9),
            nn.Linear(4, 4),
        )
        self.probe = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(4, 2))
        self.recon_head = nn.Linear(4, 4)
        self.skip_recon = False


class FrozenEncoderModeTest(unittest.TestCase):
    def test_trainer_train_keeps_only_frozen_encoder_in_eval(self):
        model = _ProbeModel()
        model.freeze_encoder()

        # Mirrors Hugging Face Trainer's model.train() call.
        returned = model.train()

        self.assertIs(returned, model)
        self.assertTrue(model.training)
        self.assertFalse(model.encoder.training)
        self.assertTrue(model.probe.training)
        self.assertFalse(any(m.training for m in model.encoder.modules()
                             if isinstance(m, nn.Dropout)))
        self.assertTrue(any(m.training for m in model.probe.modules()
                            if isinstance(m, nn.Dropout)))
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))

    def test_frozen_encoder_features_are_deterministic_in_model_train_mode(self):
        torch.manual_seed(7)
        model = _ProbeModel()
        model.freeze_encoder()
        model.train()
        x = torch.randn(8, 4)

        with torch.no_grad():
            first = model.encoder(x)
            second = model.encoder(x)

        torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)

    def test_unfreeze_restores_normal_recursive_train_behavior(self):
        model = _ProbeModel()
        model.freeze_encoder()
        model.train()
        model.unfreeze_encoder()
        model.train()

        self.assertTrue(model.encoder.training)
        self.assertTrue(any(m.training for m in model.encoder.modules()
                            if isinstance(m, nn.Dropout)))
        self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))

    def test_eval_still_sets_every_module_to_eval(self):
        model = _ProbeModel()
        model.freeze_encoder()
        returned = model.eval()

        self.assertIs(returned, model)
        self.assertFalse(model.training)
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.probe.training)


if __name__ == "__main__":
    unittest.main()
