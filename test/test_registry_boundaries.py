import os
import unittest
from unittest.mock import patch

from core.register import _skip_registry_path


class RegistryBoundaryTest(unittest.TestCase):
    def test_frozen_experimental_packages_are_skipped_by_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CSI_ENABLE_EXPERIMENTAL_REGISTRY", None)
            self.assertTrue(
                _skip_registry_path("module/models/experimental/csi_dsa_mae.py")
            )
            self.assertTrue(
                _skip_registry_path(
                    os.path.join(
                        "config", "model", "experimental", "csi_dsa_config.py"
                    )
                )
            )
            self.assertFalse(
                _skip_registry_path("module/models/csi_pretrain.py")
            )

    def test_historical_reproduction_can_opt_in(self):
        with patch.dict(
            os.environ, {"CSI_ENABLE_EXPERIMENTAL_REGISTRY": "1"}, clear=False
        ):
            self.assertFalse(
                _skip_registry_path("module/models/experimental/csi_dsa_mae.py")
            )


if __name__ == "__main__":
    unittest.main()
