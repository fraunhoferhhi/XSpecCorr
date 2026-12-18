# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Factory functions for creating layers with real spectral materials.
"""

from typing import Optional, Set

import numpy as np

from config import PolyConfig
from utils import (
    SpectralLayer,
    translate_mask_and_texture_with_cap,
)
from material_database import MaterialDatabase
from noise import generate_random_texture
from polygon import random_polygon_mask
from spectral_camera import CameraPair, SpectralMaterial


def make_spectral_layer(
    rng: np.random.Generator,
    H: int,
    W: int,
    is_background: bool,
    poly_cfg: PolyConfig,
    material_db: MaterialDatabase,
    camera_pair: CameraPair,
    used_material_ids: Optional[Set[str]] = None,
) -> Optional[SpectralLayer]:
    """
    Create a random layer with polygon mask, texture, and real spectral materials.

    Args:
        rng: Random number generator
        H, W: Image dimensions
        is_background: If True, create a full-coverage background layer
        poly_cfg: Configuration for polygon generation
        material_db: Material database to sample from
        camera_pair: Camera pair for filtering materials
        used_material_ids: Optional set of material IDs to avoid reusing

    Returns:
        SpectralLayer or None if materials couldn't be sampled
    """
    used_ids = used_material_ids or set()

    # Sample two materials that cover both camera ranges
    material1 = material_db.sample_material_for_camera_pair(
        rng, camera_pair, exclude_ids=used_ids
    )
    if material1 is None:
        return None

    # Don't reuse the same material for both slots
    exclude_for_m2 = used_ids | {material1.sample_id}
    material2 = material_db.sample_material_for_camera_pair(
        rng, camera_pair, exclude_ids=exclude_for_m2
    )
    if material2 is None:
        # Fall back to using the same material for both
        material2 = material1

    # Create alpha mask and texture
    if is_background:
        alpha = np.ones((H, W), dtype=np.float32)
        texture, _, _ = generate_random_texture(rng, width=W, height=H)
    else:
        hole = rng.random() < poly_cfg.hole_prob

        smooth_iters = int(rng.integers(
            poly_cfg.smooth_iters_range[0],
            poly_cfg.smooth_iters_range[1] + 1,
        ))
        blur_sigma = 0
        if rng.random() < poly_cfg.blur_prob:
          blur_sigma = float(rng.uniform(
              poly_cfg.blur_sigma_range[0],
              poly_cfg.blur_sigma_range[1],
          ))

        # Centered (canonical) mask
        alpha = random_polygon_mask(
            rng=rng,
            image_shape=(H, W),
            n_sides_range=poly_cfg.n_sides_range,
            radius_range_frac=poly_cfg.radius_range_frac,
            hole=hole,
            hole_size_factor=poly_cfg.hole_size_factor,
            smooth_iters=smooth_iters,
            blur_sigma=blur_sigma,
            center=None,
        )

        # Texture in canonical coordinates
        texture, _, _ = generate_random_texture(rng, width=W, height=H)

        # Translate both alpha and texture together
        alpha, texture, tx, ty, outside = translate_mask_and_texture_with_cap(
            rng=rng,
            alpha=alpha,
            texture=texture,
            max_outside_frac=float(poly_cfg.max_outside_frac),
            max_tries=int(poly_cfg.max_translation_tries),
        )

    name = "background" if is_background else "poly"

    return SpectralLayer(
        name=name,
        alpha=alpha,
        texture=texture,
        material1=material1,
        material2=material2,
    )
