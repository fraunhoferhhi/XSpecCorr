# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def _chaikin_subdivide(points, iterations=1):
    """
    Chaikin’s corner‐cutting algorithm to smooth a polygon.
    points: list of (x,y)
    iterations: how many times to apply
    """
    for _ in range(iterations):
        new_pts = []
        n = len(points)
        for i in range(n):
            p0 = np.array(points[i])
            p1 = np.array(points[(i + 1) % n])
            # Q and R are interior points
            Q = 0.75 * p0 + 0.25 * p1
            R = 0.25 * p0 + 0.75 * p1
            new_pts.append(tuple(Q))
            new_pts.append(tuple(R))
        points = new_pts
    return points


def _make_random_polygon(
    rng: np.random.Generator,
    center: Tuple[float, float],
    min_radius: float,
    max_radius: float,
    n_sides_min: int,
    n_sides_max: int,
    smooth_iters: int,
):
    cx, cy = center
    n = rng.integers(n_sides_min, n_sides_max + 1)
    angles = np.sort(rng.random(n) * 2 * np.pi)
    radii = rng.uniform(min_radius, max_radius, size=n)
    pts = [
        (cx + r * np.cos(a), cy + r * np.sin(a)) for r, a in zip(radii, angles)
    ]
    if smooth_iters > 0:
        pts = _chaikin_subdivide(pts, iterations=smooth_iters)
    return pts


def random_polygon_mask(
    rng: np.random.Generator,
    image_shape: Tuple[int, int],
    n_sides_range=(5, 12),
    radius_range_frac=(0.10, 0.35),
    hole=True,
    hole_size_factor=(0.3, 0.6),
    smooth_iters=1,
    blur_sigma=1.0,
    center=None,
):
    """
    Generate a soft alpha mask in [0,1] for a random polygon with optional hole.
    radius_range_frac are fractions of min(H,W).
    """
    H, W = image_shape
    min_rad = radius_range_frac[0] * min(H, W)
    max_rad = radius_range_frac[1] * min(H, W)

    if center is None:
        cx = rng.uniform(max_rad, W - max_rad)
        cy = rng.uniform(max_rad, H - max_rad)
        center = (cx, cy)

    shell = _make_random_polygon(
        rng=rng,
        center=center,
        min_radius=min_rad,
        max_radius=max_rad,
        n_sides_min=n_sides_range[0],
        n_sides_max=n_sides_range[1],
        smooth_iters=smooth_iters,
    )

    hole_pts = None
    if hole:
        factor = rng.uniform(hole_size_factor[0], hole_size_factor[1])
        hole_pts = _make_random_polygon(
            rng=rng,
            center=center,
            min_radius=min_rad * factor,
            max_radius=max_rad * factor,
            n_sides_min=n_sides_range[0],
            n_sides_max=n_sides_range[1],
            smooth_iters=smooth_iters,
        )

    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    shell_int = [(int(x), int(y)) for x, y in shell]
    draw.polygon(shell_int, outline=255, fill=255)

    if hole_pts:
        hole_int = [(int(x), int(y)) for x, y in hole_pts]
        draw.polygon(hole_int, outline=0, fill=0)

    mask = np.array(img, dtype=np.float32) / 255.0

    if blur_sigma > 0:
        mask = gaussian_filter(mask, sigma=blur_sigma, mode="constant")
        m = mask.max()
        if m > 0:
            mask /= m
    return mask


# Example usage
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(10)
    while True:
        # 512×512 mask, 5–12 sides, radius 50–200px, one hole, 2 smoothing passes, sigma=3 blur
        m = random_polygon_mask(
            rng=rng,
            image_shape=(512, 512),
            n_sides_range=(5, 12),
            radius_range_frac=(0.05, 0.5),
            hole=True,
            hole_size_factor=(0.3, 0.5),
            smooth_iters=2,
            blur_sigma=3,
        )
        plt.imshow(m, cmap="gray")
        plt.axis("off")
        plt.show()
