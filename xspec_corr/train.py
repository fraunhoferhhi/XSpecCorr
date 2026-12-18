"""Train a correspondence model on indexed image/flow triplets."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .augmentation import process_images
from .data import load_sample, read_list
from .models import CHECKPOINTS, build_model


class TrainingPairs(Dataset):
    def __init__(self, rows, height, width):
        self.rows, self.height, self.width = rows, height, width

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        a, b, flow, valid = load_sample(self.rows[index])
        h, w = valid.shape
        if h < self.height or w < self.width:
            raise ValueError('Training crop exceeds image dimensions')
        y = random.randint(0, h - self.height)
        x = random.randint(0, w - self.width)
        crop = (..., slice(y, y + self.height), slice(x, x + self.width))
        return a[crop], b[crop], flow[crop], valid[crop]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=CHECKPOINTS, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', help='Initialize model weights from a checkpoint')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--height', type=int, default=384)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.height, args.width) <= 0 or args.height % 32 or args.width % 32:
        parser.error('Positive steps and batch size are required, and crop dimensions must be multiples of 32')
    if args.output.exists():
        parser.error('Output checkpoint already exists')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = TrainingPairs(read_list(args.root, args.index), args.height, args.width)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    model = build_model(args.model, checkpoint=args.checkpoint, device=args.device,
                        pretrained=bool(args.checkpoint)).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step = 0
    while step < args.steps:
        for a, b, flow, valid in loader:
            a, b = process_images(a, b, 2, True, True, False, False, True, False)
            a, b, flow, valid = (t.to(args.device) for t in (a, b, flow, valid))
            if not valid.any():
                raise ValueError('Batch has no valid flow pixels')
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(a, b, flow_gt=flow, valid=valid.float(), gamma=args.gamma)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            print(f'{step}/{args.steps} loss={loss.item():.6f}', flush=True)
            if step >= args.steps:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)


if __name__ == '__main__':
    main()
