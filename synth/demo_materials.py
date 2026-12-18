#!/usr/bin/env python3
# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Quick viewer for background layer with material information (matplotlib version).

Usage:
    python view_background_mpl.py [seed]
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from config import PolyConfig, SpectralConfig, ChannelMode
from material_database import MaterialDatabase, MaterialDatabaseConfig
from spectral_camera import BandType
from layer_factory import make_spectral_layer
from utils import make_rng


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    while True:
      seed += 1

      print(f"=== Background   Layer Viewer (seed={seed}) ===\n")

      H, W = 512, 768

      spectral_cfg = SpectralConfig(
          band_from=BandType.VISIBLE,
          band_to=BandType.SWIR,
          channel_mode=ChannelMode.GRAYSCALE
      )

      material_db_cfg = MaterialDatabaseConfig(
          db_path="./usgs.db",
      )

      poly_cfg = PolyConfig()

      rng = make_rng(seed)
      material_db = MaterialDatabase(material_db_cfg)

      camera_pair = spectral_cfg.create_camera_pair()
      camera_pair.initialize(rng)

      # Create background layer
      bg_layer = make_spectral_layer(
          rng, H, W,
          is_background=True,
            poly_cfg=poly_cfg,
            material_db=material_db,
            camera_pair=camera_pair,
            used_material_ids=set(),
        )

      if bg_layer is None:
          print("ERROR: Could not create background layer!")
          return 1

      # Get images
      rgba_from = bg_layer.rgba_for_camera(camera_pair.camera_from)
      rgba_to = bg_layer.rgba_for_camera(camera_pair.camera_to)

      img_from = np.clip(rgba_from[..., :3], 0, 1)
      img_to = np.clip(rgba_to[..., :3], 0, 1)

      # Create figure
      fig, axes = plt.subplots(2, 2, figsize=(14, 10))
      fig.suptitle(f"Background Layer (seed={seed})", fontsize=14, fontweight='bold')

      # Camera FROM
      axes[0, 0].imshow(img_from)
      axes[0, 0].set_title(f"Camera FROM: {camera_pair.camera_from.band_definition.band_type.value}\n"
                          f"({camera_pair.camera_from.min_nm:.0f}-{camera_pair.camera_from.max_nm:.0f} nm)")
      axes[0, 0].axis('off')

      # Camera TO
      axes[0, 1].imshow(img_to)
      axes[0, 1].set_title(f"Camera TO: {camera_pair.camera_to.band_definition.band_type.value}\n"
                          f"({camera_pair.camera_to.min_nm:.0f}-{camera_pair.camera_to.max_nm:.0f} nm)")
      axes[0, 1].axis('off')

      # Texture
      axes[1, 0].imshow(bg_layer.texture, cmap='gray', vmin=0, vmax=1)
      axes[1, 0].set_title("Texture (material mixing weights)")
      axes[1, 0].axis('off')

      # Material info
      axes[1, 1].axis('off')
      info_text = (
          f"MATERIAL 1:\n"
          f"  ID: {bg_layer.material1.sample_id}\n"
          f"  {bg_layer.material1.description[:60]}...\n"
          f"  Range: {bg_layer.material1.min_wavelength_nm:.0f}-{bg_layer.material1.max_wavelength_nm:.0f} nm\n"
          f"\n"
          f"MATERIAL 2:\n"
          f"  ID: {bg_layer.material2.sample_id}\n"
          f"  {bg_layer.material2.description[:60]}...\n"
          f"  Range: {bg_layer.material2.min_wavelength_nm:.0f}-{bg_layer.material2.max_wavelength_nm:.0f} nm\n"
      )
      print(info_text)
      axes[1, 1].text(0.05, 0.95, info_text, transform=axes[1, 1].transAxes,
                      fontsize=10, verticalalignment='top', fontfamily='monospace',
                      bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
      axes[1, 1].set_title("Material Information")

      plt.tight_layout()
      plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())
