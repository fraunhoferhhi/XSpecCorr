# XSpecCorr model implementation: methods/RAFT/flow_predictor.py
# Copyright: original authors; see the adjacent upstream LICENSE.
# XSpecCorr integration: Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Project contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany
# Source: CVGEvaluationHyperspectralOpticalFlow, b39810778cbb6446b4c6f05d23dd23ef0a91f599

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data


from .core.raft import RAFT

MAX_FLOW = 400


def sequence_loss(flow_preds, flow_gt, valid, gamma=0.8, max_flow=MAX_FLOW):
    """Loss function defined over sequence of flow predictions"""

    n_predictions = len(flow_preds)
    flow_loss = torch.tensor(0.0, device=flow_gt.device, dtype=flow_gt.dtype)

    # exlude invalid pixels and extremely large diplacements
    mag = torch.sum(flow_gt**2, dim=1).sqrt()
    valid = (valid >= 0.5) & (mag < max_flow)

    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        i_loss = (flow_preds[i] - flow_gt).abs()
        flow_loss += i_weight * (valid[:, None] * i_loss).mean()

    return flow_loss


class RaftPredictor(nn.Module):
    def __init__(self):
        super().__init__()

        self.args = argparse.Namespace()
        self.args.small = False
        self.args.mixed_precision = True
        self.args.alternate_corr = False
        self.args.train_iters = 12
        self.args.test_iters = 32

        self.model = RAFT(self.args)

    def forward(self, image1, image2, flow_gt=None, valid=None, test_mode=False, gamma=None, return_fmaps=False):
        iters = self.args.test_iters if test_mode else self.args.train_iters
        flow_predictions = self.model(
            image1, image2, iters=iters, test_mode=test_mode, return_fmaps=return_fmaps
        )
        assert flow_gt is None or (valid is not None and gamma is not None and not return_fmaps)

        if return_fmaps:
            return flow_predictions

        loss = (
            None
            if flow_gt is None
            else sequence_loss(flow_predictions, flow_gt, valid, gamma=gamma)
        )
        flow = flow_predictions[-1]
        return flow, loss
