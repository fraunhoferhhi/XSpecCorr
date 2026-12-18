"""Compute valid-pixel EPE and aggregate by pixels or by sample."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import torch


def epe_values(prediction, target, valid):
    """Return endpoint errors on valid GT pixels, excluding nonfinite GT."""
    if prediction.shape != target.shape or target.shape[-3] != 2:
        raise ValueError('Expected matching flow tensors with two components')
    if valid.shape != target.shape[:-3] + target.shape[-2:]:
        raise ValueError('Validity mask shape does not match flow')
    mask = (valid > 0.5) & torch.isfinite(target).all(dim=-3) & (target.abs() < 1e9).all(dim=-3)
    if not torch.isfinite(prediction).all(dim=-3)[mask].all():
        raise ValueError('Nonfinite prediction on valid pixels')
    return torch.linalg.vector_norm(prediction - target, dim=-3)[mask]


class Metrics:
    """Accumulate both pixel-weighted and image-weighted metrics."""

    def __init__(self):
        self.pixels = self.samples = 0
        self.error_sum = self.sample_sum = 0.0
        self.hits = [0, 0, 0]

    def update(self, errors):
        if not errors.numel():
            return
        self.pixels += errors.numel()
        self.samples += 1
        self.error_sum += errors.double().sum().item()
        self.sample_sum += errors.double().mean().item()
        for i, t in enumerate((1, 3, 5)):
            self.hits[i] += (errors < t).sum().item()

    def result(self):
        if not self.pixels:
            raise ValueError('No valid pixels')
        return {'epe': self.error_sum / self.pixels,
                'sample_mean_epe': self.sample_sum / self.samples,
                'px1': self.hits[0] / self.pixels, 'px3': self.hits[1] / self.pixels,
                'px5': self.hits[2] / self.pixels,
                'valid_pixels': self.pixels, 'samples': self.samples}
