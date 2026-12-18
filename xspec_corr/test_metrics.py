"""Unit tests for valid-pixel metrics and spectral augmentation."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import random
import unittest

import torch

from .augmentation import process_images
from .metrics import Metrics, epe_values


class MetricsTests(unittest.TestCase):
    def test_mask_and_aggregation(self):
        gt = torch.zeros(2, 2, 2)
        pred = torch.tensor([[[3., 0.], [0., 0.]], [[4., 0.], [0., 0.]]])
        valid = torch.tensor([[1., 0.], [0., 0.]])
        errors = epe_values(pred, gt, valid)
        self.assertEqual(errors.tolist(), [5.])
        metrics = Metrics()
        metrics.update(errors)
        metrics.update(torch.zeros(3))
        result = metrics.result()
        self.assertEqual(result['epe'], 1.25)
        self.assertEqual(result['sample_mean_epe'], 2.5)
        self.assertEqual(result['valid_pixels'], 4)

    def test_invalid_and_empty(self):
        gt = torch.zeros(2, 2, 2)
        gt[:, 0, 0] = 2e9
        errors = epe_values(torch.zeros_like(gt), gt, torch.ones(2, 2))
        self.assertEqual(errors.numel(), 3)
        with self.assertRaises(ValueError):
            Metrics().result()

    def test_augmentation_constant_channels(self):
        random.seed(3)
        torch.manual_seed(3)
        a = torch.zeros(2, 3, 32, 32)
        b = torch.rand_like(a) * 255
        a, b = process_images(a, b, 2, True, True, False, False, True, False)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        self.assertEqual(a.shape, b.shape)


if __name__ == '__main__':
    unittest.main()
