#!/usr/bin/env python3
# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

import argparse
import os

import cv2
import numpy as np

from flow_viz import flow_to_image


def read_flow_file(filename: str) -> np.ndarray:
    """Read a .flo file in Middlebury format and return as numpy array [H,W,2]."""
    from utils import read_flow_flo
    flow, _ = read_flow_flo(filename)
    return flow



def process_directory(input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.endswith(".flo"):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname.replace(".flo", ".png"))
            flow = read_flow_file(in_path)
            invalid_mask = np.any(np.abs(flow) >= 1e9, axis=-1)
            flow[invalid_mask] = 0
            img = flow_to_image(flow)
            img[invalid_mask] = [0, 0, 0]
            cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert .flo files to PNG images."
    )
    parser.add_argument("input_dir", help="Directory containing .flo files")
    parser.add_argument("output_dir", help="Directory to save PNG images")
    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
