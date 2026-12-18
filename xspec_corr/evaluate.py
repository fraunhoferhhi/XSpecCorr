"""Evaluate a checkpoint on a Synth directory or a triplet index."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import argparse
import json
from pathlib import Path

import torch

from .data import load_sample, read_list
from .metrics import Metrics, epe_values
from .models import CHECKPOINTS, build_model, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=CHECKPOINTS, required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--index')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = read_list(args.root, args.index)
    model = build_model(args.model, args.checkpoint, args.device)
    total, samples, sample_epe = Metrics(), [], {}
    with torch.inference_mode():
        for row in rows:
            a, b, gt, valid = load_sample(row)
            pred = predict(model, a[None].to(args.device), b[None].to(args.device))[0].cpu()
            errors = epe_values(pred, gt, valid)
            total.update(errors)
            if errors.numel():
                sample_epe[row[2].name] = errors.double().mean().item()
                samples.append({'sample': row[2].stem, 'epe': errors.double().mean().item(),
                                'valid_pixels': errors.numel()})
    groups = {}
    for index in sorted(args.root.glob('index_*.txt')):
        values = []
        for line in index.read_text(encoding='utf-8-sig').splitlines():
            fields = line.split()
            if fields and Path(fields[-1].replace('\\', '/')).name in sample_epe:
                values.append(sample_epe[Path(fields[-1].replace('\\', '/')).name])
        if values:
            groups[index.stem] = {'sample_mean_epe': sum(values) / len(values), 'samples': len(values)}
    result = {'model': args.model, 'aggregation': 'EPE pooled over valid pixels; sample_mean_epe averages images',
              'metrics': total.result(), 'groups': groups, 'samples': samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
