"""Optional checkpoint loading and inference smoke tests."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import os
import unittest

import torch

from .models import CHECKPOINTS, build_model, predict


@unittest.skipUnless(os.environ.get('XSPEC_TEST_MODELS') == '1', 'Set XSPEC_TEST_MODELS=1 to test checkpoints')
class CheckpointTests(unittest.TestCase):
    def test_all_checkpoints(self):
        torch.set_num_threads(2)
        for name in CHECKPOINTS:
            with self.subTest(model=name), torch.inference_mode():
                model = build_model(name)
                flow = predict(model, torch.zeros(1, 1, 128, 160), torch.ones(1, 1, 128, 160))
                self.assertEqual(tuple(flow.shape), (1, 2, 128, 160))
                self.assertTrue(torch.isfinite(flow).all())
                del model


if __name__ == '__main__':
    unittest.main()
