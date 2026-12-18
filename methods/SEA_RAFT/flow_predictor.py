# XSpecCorr model implementation: methods/SEA_RAFT/flow_predictor.py
# Copyright: original authors; see the adjacent upstream LICENSE.
# XSpecCorr integration: Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Project contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany
# Source: CVGEvaluationHyperspectralOpticalFlow, b39810778cbb6446b4c6f05d23dd23ef0a91f599

import torch
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data

from .config.parser import json_to_args
from .core.loss import sequence_loss
from .core.raft import RAFT
from .core.utils.utils import load_ckpt


class SeaRaftPredictor(nn.Module):
    def __init__(self):
        super().__init__()

        args = json_to_args(str(Path(__file__).parent / "config/eval/sintel-M.json"))
        self.model = RAFT(args)
        self.args = args
        self.args.train_iters = 4
        self.args.test_iters = 16

    def forward(self, image1, image2, flow_gt=None, valid=None, test_mode=False, gamma=None, return_fmaps=False):
        iters = self.args.test_iters if test_mode else self.args.train_iters
        output = self.model(
            image1,
            image2,
            flow_gt=flow_gt,
            iters=iters,
            test_mode=test_mode, return_fmaps=return_fmaps
        )
        assert flow_gt is None or (valid is not None and gamma is not None and not return_fmaps)

        if return_fmaps:
            return output

        loss = (
            None
            if flow_gt is None
            else sequence_loss(output, flow_gt, valid, gamma=gamma)
        )
        flow_final = output["flow"][-1]
        info_final = output["info"][-1]
        return flow_final, loss
