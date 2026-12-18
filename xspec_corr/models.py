"""Load the five XSpecCorr predictors and estimate dense pixel displacement."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    'raft': 'raft-sintel_xspec_v1.pth',
    'dip': 'dip-sintel_xspec_v1.pth',
    'gma': 'gma-sintel_xspec_v1.pth',
    'searaft': 'searaft-sintel_xspec_v1.pth',
    'skflow': 'skflow-sintel_xspec_v1.pth',
}


def build_model(name, checkpoint=None, device='cpu', pretrained=True):
    """Construct an architecture and strictly load its XSpecCorr state dictionary."""
    from methods.DIP.flow_predictor import DIPPredictor
    from methods.GMA.flow_predictor import GMAPredictor
    from methods.RAFT.flow_predictor import RaftPredictor
    from methods.SEA_RAFT.flow_predictor import SeaRaftPredictor
    from methods.SKFlow.flow_predictor import SKFlowPredictor

    constructors = {'raft': RaftPredictor, 'dip': DIPPredictor,
                    'gma': GMAPredictor, 'searaft': SeaRaftPredictor,
                    'skflow': SKFlowPredictor}
    name = name.lower().replace('-', '')
    if name not in constructors:
        raise ValueError(f'Unknown model {name}; choose from {tuple(constructors)}')
    model = constructors[name]()
    if pretrained:
        path = Path(checkpoint) if checkpoint else ROOT / 'models' / CHECKPOINTS[name]
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval()


def predict(model, image1, image2):
    """Return Bx2xHxW flow from image1 to image2 for float 0..255 inputs.

    Inputs are Bx1xHxW or Bx3xHxW on the model device. Single channels are
    replicated to match the checkpoint interfaces. Padding is removed from flow.
    """
    if image1.shape != image2.shape or image1.ndim != 4 or image1.shape[1] not in (1, 3):
        raise ValueError('Expected matching Bx1xHxW or Bx3xHxW images')
    if min(image1.shape[0], *image1.shape[-2:]) < 1:
        raise ValueError('Empty image')
    if not torch.isfinite(image1).all() or not torch.isfinite(image2).all():
        raise ValueError('Images must be finite')
    if min(image1.min().item(), image2.min().item()) < 0 or max(image1.max().item(), image2.max().item()) > 255:
        raise ValueError('Images must be in the range 0..255')
    h, w = image1.shape[-2:]
    pad = (0, max(0, 128 - w) + (-max(w, 128)) % 32,
           0, max(0, 128 - h) + (-max(h, 128)) % 32)
    def prepare(x):
        x = x.float()
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return F.pad(x, pad, mode='replicate')
    flow, _ = model(prepare(image1), prepare(image2), test_mode=True)
    return flow[..., :h, :w]
