# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Generate the complete synthetic optical flow dataset in one run.

The script iterates all configured combinations of:
- Flow type: perspective / unrestrained (non-perspective)
- Band pairing: from-band -> to-band
- Color group: grayscale / rgb

Outputs:
- <out_dir>/data/*.png and *.flo
- <out_dir>/index_*.txt grouping files
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import ZeroDatasetConfig, DatasetConfig, MultiGridDatasetConfig, PerspectiveDatasetConfig, PolyConfig, SpectralConfig
from flow_generators import CameraMotionConfig, MultiGridFlowConfig
from material_database import BALANCED_CHAPTERS, MaterialDatabase, MaterialDatabaseConfig
from sample_generator import SampleRecord, generate_sample
from spectral_camera import BandType, ChannelMode
from tqdm import tqdm
from utils import make_rng


@dataclass(frozen=True)
class ColorPreset:
    name: str
    channel_mode: ChannelMode
    bgr_wavelength_order: bool


COLOR_PRESETS: Sequence[ColorPreset] = (
    ColorPreset("grayscale", ChannelMode.GRAYSCALE, True),
    ColorPreset("rgb", ChannelMode.CONTIGUOUS, False),
)


def _sanitize_token(value: str) -> str:
    return (
        value.strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "-")
        .replace("+", "plus")
    )


def _all_non_custom_band_types() -> List[BandType]:
    return [band for band in BandType if band != BandType.CUSTOM]


def _parse_bands(value: str) -> List[BandType]:
    if value.strip().lower() == "all":
        return _all_non_custom_band_types()

    parsed: List[BandType] = []
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    by_upper_name = {band.name.upper(): band for band in _all_non_custom_band_types()}
    by_upper_value = {band.value.upper(): band for band in _all_non_custom_band_types()}

    for token in tokens:
        key = token.upper()
        if key in by_upper_name:
            parsed.append(by_upper_name[key])
            continue
        if key in by_upper_value:
            parsed.append(by_upper_value[key])
            continue
        allowed = ", ".join(sorted(by_upper_name.keys()))
        raise ValueError(f"Unknown band '{token}'. Allowed values: {allowed}, or 'all'.")

    if not parsed:
        raise ValueError("At least one band must be provided.")
    return parsed


def _build_multigrid_cfg(
    band_from: BandType,
    band_to: BandType,
    color: ColorPreset,
    material_db_cfg: MaterialDatabaseConfig,
) -> MultiGridDatasetConfig:
    return MultiGridDatasetConfig(
        H=512,
        W=768,
        num_polygons_range=(1, 6),
        poly_cfg=PolyConfig(
            n_sides_range=(4, 12),
            radius_range_frac=(0.1, 0.5),
            smooth_iters_range=(0, 3),
            blur_sigma_range=(0.0, 5.0),
            hole_prob=0.5,
            hole_size_factor=(0.3, 0.6),
            max_outside_frac=0.20,
            max_translation_tries=100,
        ),
        spectral_cfg=SpectralConfig(
            band_from=band_from,
            band_to=band_to,
            variability_frac=0.2,
            min_coverage_frac=0.8,
            channel_mode=color.channel_mode,
            bgr_wavelength_order=color.bgr_wavelength_order,
            random_camera_pairs=False,
            num_camera_pairs=1,
            allowed_band_types=[band_from, band_to],
            allow_same_band=True,
            random_channel_modes=False,
        ),
        material_db_cfg=material_db_cfg,
        mg_flow_cfg=MultiGridFlowConfig(
            grids={1: 0.1, 2: 0.1, 4: 0.01, 16: 0.005, 64: 0.001},
            background_grid=(2, 0.1),
            warp_prob=0.9,
        ),
        alpha_flow_threshold=0.5,
    )


def _build_perspective_cfg(
    band_from: BandType,
    band_to: BandType,
    color: ColorPreset,
    material_db_cfg: MaterialDatabaseConfig,
) -> PerspectiveDatasetConfig:
    return PerspectiveDatasetConfig(
        H=512,
        W=768,
        num_polygons_range=(1, 6),
        poly_cfg=PolyConfig(
            n_sides_range=(4, 12),
            radius_range_frac=(0.1, 0.5),
            smooth_iters_range=(0, 3),
            blur_sigma_range=(0.0, 5.0),
            hole_prob=0.5,
            hole_size_factor=(0.3, 0.6),
            max_outside_frac=0.20,
            max_translation_tries=100,
        ),
        spectral_cfg=SpectralConfig(
            band_from=band_from,
            band_to=band_to,
            variability_frac=0.2,
            min_coverage_frac=0.8,
            channel_mode=color.channel_mode,
            bgr_wavelength_order=color.bgr_wavelength_order,
            random_camera_pairs=False,
            num_camera_pairs=1,
            allowed_band_types=[band_from, band_to],
            allow_same_band=True,
            random_channel_modes=False,
        ),
        material_db_cfg=material_db_cfg,
        camera_motion_cfg=CameraMotionConfig(
            mag_range_frac=(1.0, 2.0),
            camera_to_nearest_range=(15.0, 20.0),
            inter_object_depth_range=(0.5, 1.0),
        ),
        alpha_flow_threshold=0.5,
    )


def _format_record_line(record: SampleRecord) -> str:
    return f"{record.img_from_relpath} {record.img_to_relpath} {record.flow_relpath}"


def _write_index(path: Path, records: Iterable[SampleRecord]) -> None:
    lines = [_format_record_line(record) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _build_indexes(out_dir: Path, records: List[SampleRecord]) -> None:
    by_flow: Dict[str, List[SampleRecord]] = {}
    by_band_pair: Dict[str, List[SampleRecord]] = {}
    by_color: Dict[str, List[SampleRecord]] = {}
    by_chapter: Dict[str, List[SampleRecord]] = {}

    for record in records:
        flow_key = record.group_tags["flow_type"]
        by_flow.setdefault(flow_key, []).append(record)

        band_key = f"{record.band_from}_to_{record.band_to}"
        by_band_pair.setdefault(band_key, []).append(record)

        color_key = record.group_tags["color_group"]
        by_color.setdefault(color_key, []).append(record)

        for chapter in sorted(record.chapters):
            by_chapter.setdefault(chapter, []).append(record)

    for flow_key, grouped in sorted(by_flow.items()):
        _write_index(out_dir / f"index_flow_{_sanitize_token(flow_key)}.txt", grouped)

    for band_key, grouped in sorted(by_band_pair.items()):
        _write_index(out_dir / f"index_band_{_sanitize_token(band_key)}.txt", grouped)

    for color_key, grouped in sorted(by_color.items()):
        _write_index(out_dir / f"index_color_{_sanitize_token(color_key)}.txt", grouped)

    for chapter, grouped in sorted(by_chapter.items()):
        _write_index(out_dir / f"index_chapter_{_sanitize_token(chapter)}.txt", grouped)


# Directed spectral pairs evaluated in Section 4.2 of the paper.
PAPER_PAIRS = (
    (BandType.LWIR, BandType.MWIR), (BandType.LWIR, BandType.SWIR),
    (BandType.MWIR, BandType.SWIR), (BandType.NIR, BandType.SWIR),
    (BandType.NIR, BandType.UV), (BandType.NIR, BandType.VISIBLE),
    (BandType.SWIR, BandType.UV), (BandType.SWIR, BandType.VISIBLE),
    (BandType.UV, BandType.VISIBLE),
)


def _build_zero_cfg(band_from, band_to, color, material_db_cfg):
    base = _build_multigrid_cfg(band_from, band_to, color, material_db_cfg)
    values = {k: v for k, v in vars(base).items() if k != "mg_flow_cfg"}
    return ZeroDatasetConfig(**values)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate complete optical-flow dataset and indexes.")
    parser.add_argument("--out-dir", type=Path, default=Path("./synthetic_flow_samples"))
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--samples-per-combination", type=int, default=30)
    parser.add_argument(
        "--raw-folder",
        type=str,
        default=None,
        help=(
            "Path to USGS ASCII raw data folder. "
            "If ./usgs.db does not exist, the database will be created from this folder."
        ),
    )
    parser.add_argument(
        "--bands",
        type=str,
        default="all",
        help="Comma-separated band list (e.g. Visible,NIR,SWIR) or 'all'.",
    )
    parser.add_argument(
        "--allow-same-band",
        action="store_true",
        help="Include combinations where from-band == to-band.",
    )
    parser.add_argument("--pairs", choices=("all", "paper"), default="all",
                        help="Use all ordered pairs or the nine directed paper pairs.")
    parser.add_argument("--flows", default="unrestrained,perspective",
                        help="Comma-separated unrestrained,perspective,zero.")
    parser.add_argument("--colors", default="grayscale,rgb",
                        help="Comma-separated grayscale,rgb.")
    parser.add_argument("--polygons", type=int, default=None,
                        help="Fixed number of foreground polygons; default 1-6.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir: Path = args.out_dir
    if args.samples_per_combination <= 0:
        raise ValueError("--samples-per-combination must be positive")
    bands = _parse_bands(args.bands)
    if len(set(bands)) != len(bands):
        raise ValueError("Duplicate bands are not allowed")
    if len(bands) < 2 and not args.allow_same_band:
        raise ValueError("At least two bands are required")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    flows = tuple(x.strip() for x in args.flows.split(","))
    colors = tuple(x.strip() for x in args.colors.split(","))
    if not flows or len(set(flows)) != len(flows) or not set(flows) <= {"unrestrained", "perspective", "zero"}:
        raise ValueError("Invalid --flows")
    if not colors or len(set(colors)) != len(colors) or not set(colors) <= {"grayscale", "rgb"}:
        raise ValueError("Invalid --colors")
    if args.polygons is not None and args.polygons < 1:
        raise ValueError("--polygons must be positive")
    flow_types = flows
    selected_colors = [c for c in COLOR_PRESETS if c.name in colors]
    if args.pairs == "paper":
        if args.bands != "all" or args.allow_same_band:
            raise ValueError("--pairs paper cannot be combined with --bands or --allow-same-band")
        pairs = PAPER_PAIRS
    else:
        pairs = [(a, b) for a, b in product(bands, bands) if args.allow_same_band or a != b]
    combinations = [(f, a, b, c) for f, (a, b), c in product(flow_types, pairs, selected_colors)]
    if not combinations:
        raise ValueError("No combinations selected")

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    material_db_cfg = MaterialDatabaseConfig(
        db_path="./usgs.db",
        raw_folder=args.raw_folder,
        chapters=BALANCED_CHAPTERS,
        min_coverage_frac=0.8,
        cache_materials=True,
        balanced_sampling=True,
    )
    # Force DB creation/loading once before generation starts.
    MaterialDatabase(material_db_cfg).get_stats()

    total_requested = len(combinations) * args.samples_per_combination
    max_attempts = max(args.samples_per_combination * 4, args.samples_per_combination)
    total_attempts = len(combinations) * max_attempts
    print(
        f"Generating up to {total_requested} samples across {len(combinations)} combinations "
        f"over {total_attempts} attempts..."
    )

    material_db = MaterialDatabase(material_db_cfg)
    successful_by_combo: Dict[Tuple[str, str, str, str], List[SampleRecord]] = {}
    sample_counter = 0

    def _run_task(
        seed: int,
        cfg: DatasetConfig,
        sample_id: str,
        flow_type: str,
        color_name: str,
    ) -> Optional[SampleRecord]:
        rng = make_rng(seed)
        camera_pair = cfg.spectral_cfg.create_camera_pair()
        camera_pair.initialize(rng)

        return generate_sample(
            sample_seed=seed,
            out_dir=data_dir,
            cfg=cfg,
            material_db=material_db,
            camera_pair=camera_pair,
            filename_stem=sample_id,
            relative_base_dir=out_dir,
            group_tags={
                "flow_type": flow_type,
                "color_group": color_name,
            },
        )

    with tqdm(
        total=total_attempts,
        desc="Generating samples",
        unit="attempt",
        dynamic_ncols=True,
        bar_format="{desc}: {n_fmt}/{total_fmt} |{bar}| [{elapsed}<{remaining}, {rate_fmt}]",
    ) as pbar:
        for flow_type, band_from, band_to, color in combinations:
            combo_key = (flow_type, band_from.value, band_to.value, color.name)
            if flow_type == "zero":
                cfg = _build_zero_cfg(band_from, band_to, color, material_db_cfg)
            elif flow_type == "perspective":
                cfg = _build_perspective_cfg(band_from, band_to, color, material_db_cfg)
            else:
                cfg = _build_multigrid_cfg(band_from, band_to, color, material_db_cfg)

            if args.polygons is not None:
                cfg.num_polygons_range = (args.polygons, args.polygons)
                cfg.require_full_layers = True
            for attempt_index in range(max_attempts):
                seed = args.global_seed + sample_counter
                sample_id = f"sample_{sample_counter:07d}"
                sample_counter += 1

                record = _run_task(
                    seed=seed,
                    cfg=cfg,
                    sample_id=sample_id,
                    flow_type=flow_type,
                    color_name=color.name,
                )
                pbar.update(1)
                if record is None:
                    continue
                combo_successes = successful_by_combo.setdefault(combo_key, [])
                combo_successes.append(record)
                if len(combo_successes) >= args.samples_per_combination:
                    skipped = max_attempts - (attempt_index + 1)
                    if skipped > 0:
                        pbar.total = max(pbar.n, pbar.total - skipped)
                        pbar.refresh()
                    break

    records: List[SampleRecord] = []
    for flow_type, band_from, band_to, color in combinations:
        combo_key = (flow_type, band_from.value, band_to.value, color.name)
        selected = successful_by_combo.get(combo_key, [])[:args.samples_per_combination]

        records.extend(selected)
        print(
            f"  {flow_type} | {band_from.value}->{band_to.value} | {color.name}: "
            f"{len(selected)} successes"
        )


    _build_indexes(out_dir, records)
    manifest = {
        "schema_version": 1,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "requested": total_requested,
        "generated": len(records),
        "complete": len(records) == total_requested,
        "flow_convention": "img_from to img_to, pixel displacement [u,v]; invalid = 2e9",
        "samples": [
            {
                **{k: v for k, v in vars(r).items() if k != "chapters"},
                "chapters": sorted(r.chapters),
            } for r in records
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(records)} samples in {data_dir}")
    print(f"Wrote index files in {out_dir}")
    if len(records) != total_requested:
        raise RuntimeError(f"Incomplete generation: {len(records)}/{total_requested}")


if __name__ == "__main__":
    main()
