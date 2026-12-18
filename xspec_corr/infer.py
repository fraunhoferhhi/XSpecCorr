"""Estimate a flow field from two image files."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import argparse
import struct
from pathlib import Path

import torch

from .data import read_image
from .models import CHECKPOINTS, build_model, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=CHECKPOINTS, required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--from-image', required=True)
    parser.add_argument('--to-image', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    model = build_model(args.model, args.checkpoint, args.device)
    with torch.inference_mode():
        a = read_image(args.from_image)[None].to(args.device)
        b = read_image(args.to_image)[None].to(args.device)
        flow = predict(model, a, b)[0].permute(1, 2, 0).cpu().numpy().astype('<f4')
    h, w = flow.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as f:
        f.write(struct.pack('<fii', 202021.25, w, h))
        f.write(flow.tobytes())


if __name__ == '__main__':
    main()
