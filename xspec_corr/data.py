"""Read XSpecCorr image pairs, Middlebury flow, and portable split lists."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image
import torch


def read_image(path):
    with Image.open(path) as image:
        array = np.array(image.convert('RGB'), dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1)


def read_flow(path):
    with open(path, 'rb') as f:
        header = f.read(12)
        if len(header) != 12:
            raise ValueError(f'Incomplete flow header: {path}')
        magic, w, h = struct.unpack('<fii', header)
        if magic != 202021.25 or min(w, h) <= 0:
            raise ValueError(f'Invalid flow header: {path}')
        payload = f.read()
    if len(payload) != w * h * 8:
        raise ValueError(f'Invalid flow length: {path}')
    flow = np.frombuffer(payload, dtype='<f4').reshape(h, w, 2).copy()
    valid = np.isfinite(flow).all(-1) & (np.abs(flow) < 1e9).all(-1)
    flow[~valid] = 0
    return torch.from_numpy(flow).permute(2, 0, 1), torch.from_numpy(valid)


def read_list(root, index=None):
    """Read relative triplets or discover files under root/data or root."""
    root = Path(root)
    if index is None:
        base = root / 'data' if (root / 'data').is_dir() else root
        rows = [(p.with_name(p.name.replace('_flow.flo', '_img_from.png')),
                 p.with_name(p.name.replace('_flow.flo', '_img_to.png')), p)
                for p in sorted(base.glob('*_flow.flo'))]
    else:
        rows = []
        index = Path(index)
        if not index.is_absolute():
            index = root / index
        for line in index.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [s.strip() for s in line.split('|')] if '|' in line else line.split()
            if len(parts) != 3:
                raise ValueError(f'Expected three paths in {index}: {line}')
            # Published training lists may contain original /mnt/datasets paths.
            paths = [root / (re.split(r'[/\\]', p)[-1] if p.startswith(('/', '\\')) or re.match(r'^[A-Za-z]:', p) else p)
                     for p in parts]
            rows.append(tuple(paths))
    if not rows:
        raise ValueError(f'No samples found under {root}')
    for row in rows:
        for path in row:
            if not path.is_file():
                raise FileNotFoundError(path)
    return rows


def load_sample(row):
    a, b, flow = row
    image1, image2 = read_image(a), read_image(b)
    gt, valid = read_flow(flow)
    if image1.shape != image2.shape or image1.shape[-2:] != gt.shape[-2:]:
        raise ValueError(f'Image/flow shape mismatch: {flow}')
    return image1, image2, gt, valid
