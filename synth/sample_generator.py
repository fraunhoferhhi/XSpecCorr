# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Unified sample generation for synthetic optical flow datasets with real spectral data.

Supports:
- Multiple random camera pairs with folder organization
- BGR wavelength ordering
- Grayscale outputs
- Balanced material sampling across chapters

"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import numpy as np
from PIL import Image

from config import DatasetConfig
from utils import (
    SpectralLayer,
    build_visible_flow_and_valid_mask,
    composite_rgba_stack,
    make_rng,
    warp_rgba_with_flow_B2A,
    write_flow_flo,
)
from layer_factory import make_spectral_layer
from material_database import MaterialDatabase
from spectral_camera import CameraPair, CameraPairGenerator


@dataclass
class SampleRecord:
    """Metadata for a generated sample and its output files."""
    sample_id: str
    img_from_relpath: str
    img_to_relpath: str
    flow_relpath: str
    chapters: Set[str]
    band_from: str
    band_to: str
    channel_mode: str
    bgr_wavelength_order: bool
    group_tags: Dict[str, str]
    sample_seed: int = 0
    camera_ranges_nm: Dict[str, List[float]] = field(default_factory=dict)


def generate_sample(
    sample_seed: int,
    out_dir: Path,
    cfg: DatasetConfig,
    material_db: MaterialDatabase,
    camera_pair: CameraPair,
    filename_stem: Optional[str] = None,
    relative_base_dir: Optional[Path] = None,
    group_tags: Optional[Dict[str, str]] = None,
) -> Optional[SampleRecord]:
    """
    Generate one optical flow sample with real spectral materials.

    Outputs:
      - {stem}_img_to.png (camera_to)
      - {stem}_img_from.png (camera_from)
      - {stem}_flow.flo (optical flow from img_from to img_to)

    Args:
        sample_seed: Seed for reproducible generation
        out_dir: Output directory
        cfg: Dataset configuration
        material_db: Material database
        camera_pair: Initialized camera pair
        filename_stem: Optional stem for output filenames. Defaults to seed-based name.
        relative_base_dir: Base directory for relative paths in SampleRecord
        group_tags: Optional grouping tags attached to the sample metadata

    Returns:
        SampleRecord if sample was generated successfully, otherwise None
    """
    rng = make_rng(sample_seed)
    H, W = cfg.H, cfg.W

    # Create flow generator from config
    flow_generator = cfg.create_flow_generator()

    # Track used material IDs to encourage variety
    used_material_ids: Set[str] = set()

    # Create layers: background + N polygons (ordered back-to-front)
    n_polys = int(rng.integers(
        cfg.num_polygons_range[0],
        cfg.num_polygons_range[1] + 1,
    ))

    layers: List[SpectralLayer] = []

    # Background layer
    bg_layer = make_spectral_layer(
        rng, H, W,
        is_background=True,
        poly_cfg=cfg.poly_cfg,
        material_db=material_db,
        camera_pair=camera_pair,
        used_material_ids=used_material_ids,
    )
    if bg_layer is None:
        return None

    layers.append(bg_layer)
    used_material_ids.add(bg_layer.material1.sample_id)
    used_material_ids.add(bg_layer.material2.sample_id)

    # Polygon layers
    for _ in range(n_polys):
        poly_layer = make_spectral_layer(
            rng, H, W,
            is_background=False,
            poly_cfg=cfg.poly_cfg,
            material_db=material_db,
            camera_pair=camera_pair,
            used_material_ids=used_material_ids,
        )
        if poly_layer is None:
            if cfg.require_full_layers:
                return None
            continue

        layers.append(poly_layer)
        used_material_ids.add(poly_layer.material1.sample_id)
        used_material_ids.add(poly_layer.material2.sample_id)

    if len(layers) < 1:
        print(f"Warning: No layers created for seed {sample_seed}")
        return None

    # Build per-layer RGBA for camera_to (img_to)
    rgba_to_layers = [
        layer.rgba_for_camera(camera_pair.camera_to) for layer in layers
    ]

    # Composite to get img_to
    img_to_rgb, _ = composite_rgba_stack(rgba_to_layers)
    img_to_rgb_u8 = np.clip((img_to_rgb * 255.0), 0, 255).astype(np.uint8)

    # Generate per-layer flows (B->A, i.e., from->to)
    U_layers, V_layers, _ = flow_generator.generate_flows(
        rng, H, W, len(layers)
    )

    # Build per-layer RGBA for camera_from (img_from) by warping
    rgba_from_layers: List[np.ndarray] = []
    for i, layer in enumerate(layers):
        U = U_layers[i]
        V = V_layers[i]
        rgba_to_for_from = layer.rgba_for_camera(camera_pair.camera_from)
        rgba_from = warp_rgba_with_flow_B2A(
            rgba_to_for_from, U, V, border_mode=cv2.BORDER_CONSTANT
        )
        rgba_from_layers.append(rgba_from)

    # Composite to get img_from
    img_from_rgb, _ = composite_rgba_stack(rgba_from_layers)
    img_from_rgb_u8 = np.clip((img_from_rgb * 255.0), 0, 255).astype(np.uint8)

    # Compute visible-layer flow and validity mask
    U_vis, V_vis, valid_mask_u8, _ = build_visible_flow_and_valid_mask(
        rgba_A_layers=rgba_to_layers,
        rgba_B_layers=rgba_from_layers,
        U_layers=U_layers,
        V_layers=V_layers,
        alpha_threshold=cfg.alpha_flow_threshold,
    )

    # Create flow array (H, W, 2) with [u, v] components
    flow_uv = np.stack([U_vis, V_vis], axis=-1).astype(np.float32)

    # Save outputs
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = filename_stem or f"seed{sample_seed}"
    img_to_path = out_dir / f"{stem}_img_to.png"
    img_from_path = out_dir / f"{stem}_img_from.png"
    flow_path = out_dir / f"{stem}_flow.flo"

    Image.fromarray(img_to_rgb_u8).save(img_to_path)
    Image.fromarray(img_from_rgb_u8).save(img_from_path)
    write_flow_flo(flow_uv, valid_mask_u8, flow_path)

    chapters = {
        layer.material1.chapter
        for layer in layers
        if layer.material1.chapter
    } | {
        layer.material2.chapter
        for layer in layers
        if layer.material2.chapter
    }
    rel_base = relative_base_dir or out_dir

    return SampleRecord(
        sample_id=stem,
        img_from_relpath=img_from_path.relative_to(rel_base).as_posix(),
        img_to_relpath=img_to_path.relative_to(rel_base).as_posix(),
        flow_relpath=flow_path.relative_to(rel_base).as_posix(),
        chapters=chapters,
        band_from=camera_pair.camera_from.band_definition.band_type.value,
        band_to=camera_pair.camera_to.band_definition.band_type.value,
        channel_mode=camera_pair.camera_from.channel_config.mode.value,
        bgr_wavelength_order=camera_pair.camera_from.channel_config.bgr_wavelength_order,
        group_tags=group_tags or {},
        sample_seed=sample_seed,
        camera_ranges_nm={
            "from": [float(camera_pair.camera_from.min_nm), float(camera_pair.camera_from.max_nm)],
            "to": [float(camera_pair.camera_to.min_nm), float(camera_pair.camera_to.max_nm)],
        },
    )


def generate_dataset_records(
    out_dir: Path,
    cfg: DatasetConfig,
    num_samples: int,
    global_seed: int = 0,
    show_progress: bool = True,
) -> List[SampleRecord]:
    """
    Generate a full dataset with the given configuration.

    Supports multiple random camera pairs organized into subfolders.

    Args:
        out_dir: Output directory
        cfg: Dataset configuration
        num_samples: Number of samples to generate
        global_seed: Starting seed
        show_progress: Whether to show progress bar

    Returns:
        List of successfully generated SampleRecord entries
    """
    # Initialize material database
    material_db = MaterialDatabase(cfg.material_db_cfg)

    # Print material database stats
    stats = material_db.get_stats()
    sampling_counts = stats.get('sampling_groups') or stats.get('chapters', {})
    sampling_label = "sampling groups" if stats.get('sampling_groups') else "chapters"
    print(f"Material database: {stats['filtered_samples']} samples from {sampling_label}:")
    for group_name, count in sampling_counts.items():
        print(f"  - {group_name}: {count} samples")

    rng = make_rng(global_seed)

    # Determine camera pairs to use
    if cfg.spectral_cfg.random_camera_pairs:
        camera_pairs = _generate_camera_pairs(rng, cfg, material_db)
    else:
        # Single predefined camera pair
        camera_pair = cfg.spectral_cfg.create_camera_pair()
        camera_pair.initialize(rng)
        camera_pairs = [camera_pair]

    # Print camera pair info
    print(f"\nUsing {len(camera_pairs)} camera pair(s):")
    for i, cp in enumerate(camera_pairs):
        print(f"  [{i}] {cp.name}")
        print(f"      From: {cp.camera_from.get_channel_info()}")
        print(f"      To:   {cp.camera_to.get_channel_info()}")

    # Validate materials for each camera pair
    for cp in camera_pairs:
        valid_materials = material_db.get_materials_for_camera_pair(cp)
        print(f"\n  {cp.name}: {len(valid_materials)} valid materials")

        if len(valid_materials) < 2:
            raise RuntimeError(
                f"Not enough materials ({len(valid_materials)}) cover the required "
                f"wavelength ranges for {cp.name}. Try different band types."
            )

    # Distribute samples across camera pairs
    samples_per_pair = _distribute_samples(num_samples, len(camera_pairs), cfg)

    # Generate samples
    if show_progress:
        from tqdm import tqdm

    records: List[SampleRecord] = []
    sample_idx = 0

    for pair_idx, camera_pair in enumerate(camera_pairs):
        n_samples_for_pair = samples_per_pair[pair_idx]

        if n_samples_for_pair == 0:
            continue

        # Create subfolder for this camera pair if using multiple pairs
        if len(camera_pairs) > 1:
            pair_out_dir = out_dir / camera_pair.get_folder_name()
        else:
            pair_out_dir = out_dir

        print(f"\nGenerating {n_samples_for_pair} samples for {camera_pair.name}...")

        if show_progress:
            iterator = tqdm(range(n_samples_for_pair), desc=f"  {camera_pair.name}")
        else:
            iterator = range(n_samples_for_pair)

        for i in iterator:
            seed = global_seed + sample_idx
            record = generate_sample(
                seed,
                pair_out_dir,
                cfg,
                material_db,
                camera_pair,
                relative_base_dir=out_dir,
            )
            if record is not None:
                records.append(record)
            sample_idx += 1

        # Write camera pair metadata
        _write_camera_pair_metadata(pair_out_dir, camera_pair)

    print(f"\nSuccessfully generated {len(records)}/{num_samples} samples")
    return records


def generate_dataset(
    out_dir: Path,
    cfg: DatasetConfig,
    num_samples: int,
    global_seed: int = 0,
    show_progress: bool = True,
) -> int:
    """Backward-compatible wrapper returning only the success count."""
    return len(
        generate_dataset_records(
            out_dir=out_dir,
            cfg=cfg,
            num_samples=num_samples,
            global_seed=global_seed,
            show_progress=show_progress,
        )
    )


def _generate_camera_pairs(
    rng: np.random.Generator,
    cfg: DatasetConfig,
    material_db: MaterialDatabase,
) -> List[CameraPair]:
    """Generate random camera pairs."""
    generator = cfg.spectral_cfg.create_camera_pair_generator()
    num_pairs = cfg.spectral_cfg.num_camera_pairs

    camera_pairs = []
    max_attempts = num_pairs * 10
    attempts = 0

    while len(camera_pairs) < num_pairs and attempts < max_attempts:
        attempts += 1

        # Generate a candidate pair
        candidate = generator.generate(rng)

        # Check if we have enough materials for this pair
        valid_materials = material_db.get_materials_for_camera_pair(candidate)

        if len(valid_materials) >= 2:
            # Ensure unique name
            base_name = candidate.name
            suffix = 1
            while any(cp.name == candidate.name for cp in camera_pairs):
                candidate.name = f"{base_name}_{suffix}"
                suffix += 1

            camera_pairs.append(candidate)

    if len(camera_pairs) == 0:
        raise RuntimeError("Could not generate any valid camera pairs")

    return camera_pairs


def _distribute_samples(
    total_samples: int,
    num_pairs: int,
    cfg: DatasetConfig,
) -> List[int]:
    """Distribute samples across camera pairs."""
    if cfg.samples_per_camera_pair is not None:
        # Fixed number per pair
        return [min(cfg.samples_per_camera_pair, total_samples // num_pairs)] * num_pairs
    else:
        # Distribute evenly
        base = total_samples // num_pairs
        remainder = total_samples % num_pairs

        distribution = [base] * num_pairs
        for i in range(remainder):
            distribution[i] += 1

        return distribution


def _write_camera_pair_metadata(out_dir: Path, camera_pair: CameraPair) -> None:
    """Write camera pair metadata to a text file."""
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = out_dir / "camera_pair_info.txt"

    with open(metadata_path, "w") as f:
        f.write(f"Camera Pair: {camera_pair.name}\n")
        f.write(f"\n")
        f.write(f"Camera From:\n")
        f.write(f"  Band: {camera_pair.camera_from.band_definition.band_type.value}\n")
        f.write(f"  Range: {camera_pair.camera_from.min_nm:.1f} - {camera_pair.camera_from.max_nm:.1f} nm\n")
        f.write(f"  Channels: {camera_pair.camera_from.get_channel_info()}\n")
        f.write(f"\n")
        f.write(f"Camera To:\n")
        f.write(f"  Band: {camera_pair.camera_to.band_definition.band_type.value}\n")
        f.write(f"  Range: {camera_pair.camera_to.min_nm:.1f} - {camera_pair.camera_to.max_nm:.1f} nm\n")
        f.write(f"  Channels: {camera_pair.camera_to.get_channel_info()}\n")
