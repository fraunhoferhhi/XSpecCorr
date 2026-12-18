# XSpecCorr model implementation: methods/DIP/flow_predictor.py
# Copyright: original authors; see the adjacent upstream LICENSE.
# XSpecCorr integration: Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Project contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany
# Source: CVGEvaluationHyperspectralOpticalFlow, b39810778cbb6446b4c6f05d23dd23ef0a91f599

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data


from .nets.dip import DIP


def sequence_loss(flow_preds, flow_gt, valid, gamma):
    """
    valid: (2, 384, 512) (B, H, W) -> (B, 1, H, W)
    flow_preds[0]: (B, 2, H, W)
    flow_gt: (B, 2, H, W)
    """
    n_predictions = len(flow_preds)
    flow_loss = torch.tensor(0.0, device=flow_gt.device, dtype=flow_gt.dtype)
    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        i_loss = torch.abs(flow_preds[i] - flow_gt)
        flow_loss += i_weight * (valid.unsqueeze(1) * i_loss).mean()

    return flow_loss


class DIPPredictor(nn.Module):
    def __init__(self):
        super().__init__()

        self.args = argparse.Namespace()
        self.args.small = False
        self.args.mixed_precision = True
        self.args.alternate_corr = False
        self.args.train_iters = 6
        self.args.test_iters = 20

        self.model = DIP(max_offset=256, mixed_precision=False, test_mode=False)


    def forward(self, image1, image2, flow_gt=None, valid=None, test_mode=False, gamma=None, return_fmaps=False):
        iters = self.args.test_iters if test_mode else self.args.train_iters
        if test_mode:
            self.model.test_mode = True
        flow_predictions = self.model(
            image1, image2, iters=iters, init_flow=None, return_fmaps=return_fmaps
        )
        self.model.test_mode = False
        assert flow_gt is None or (valid is not None and gamma is not None and not return_fmaps)

        if return_fmaps:
          return flow_predictions

        loss = (
            None
            if flow_gt is None
            else sequence_loss(flow_predictions, flow_gt, valid, gamma=gamma)
        )
        if test_mode:
          flow = flow_predictions
        else:
          flow = flow_predictions[-1]
        return flow, loss
