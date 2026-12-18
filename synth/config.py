# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Configuration dataclasses for synthetic optical flow dataset generation.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from flow_generators import (
    CameraMotionConfig,
    FlowGenerator,
    ZeroFlowGenerator,
    MultiGridFlowConfig,
    MultiGridFlowGenerator,
    PerspectiveFlowGenerator,
)
from material_database import MaterialDatabaseConfig, BALANCED_CHAPTERS
from spectral_camera import (
    BandType,
    CameraPair,
    CameraPairGenerator,
    ChannelConfig,
    ChannelMode,
)


@dataclass
class PolyConfig:
    """Configuration for polygon layer generation."""
    n_sides_range: Tuple[int, int] = (5, 12)
    radius_range_frac: Tuple[float, float] = (0.12, 0.40)
    smooth_iters_range: Tuple[int, int] = (0, 3)
    blur_prob: float = 0.5
    blur_sigma_range: Tuple[float, float] = (0.5, 2.0)
    hole_prob: float = 0.5
    hole_size_factor: Tuple[float, float] = (0.3, 0.6)
    max_outside_frac: float = 0.40
    max_translation_tries: int = 100


@dataclass
class SpectralConfig:
    """Configuration for spectral/camera settings."""
    # Fixed band configuration (used when random_camera_pairs=False)
    band_from: BandType = BandType.VISIBLE
    band_to: BandType = BandType.NIR
    variability_frac: float = 0.2  # 20% variability on band bounds
    min_coverage_frac: float = 0.8  # Materials must cover 80% of each band

    # Channel configuration
    channel_mode: ChannelMode = ChannelMode.CONTIGUOUS
    bgr_wavelength_order: bool = True  # B=low wavelengths, R=high wavelengths

    # Random camera pair generation
    random_camera_pairs: bool = False
    num_camera_pairs: int = 1  # Number of different camera pairs to generate
    allowed_band_types: Optional[List[BandType]] = None
    allow_same_band: bool = False
    random_channel_modes: bool = False  # If True, randomize channel modes too

    def create_channel_config(self) -> ChannelConfig:
        """Create the channel configuration."""
        return ChannelConfig(
            mode=self.channel_mode,
            bgr_wavelength_order=self.bgr_wavelength_order,
        )

    def create_camera_pair(self) -> CameraPair:
        """Create a single camera pair for this configuration."""
        return CameraPair.from_band_types(
            self.band_from,
            self.band_to,
            self.variability_frac,
            self.create_channel_config(),
        )

    def create_camera_pair_generator(self) -> CameraPairGenerator:
        """Create a camera pair generator for random pairs."""
        channel_modes = (
            list(ChannelMode) if self.random_channel_modes
            else [self.channel_mode]
        )

        return CameraPairGenerator(
            allowed_band_types=self.allowed_band_types,
            allow_same_band=self.allow_same_band,
            variability_frac=self.variability_frac,
            channel_modes=channel_modes,
            bgr_ordering=self.bgr_wavelength_order,
        )


@dataclass
class DatasetConfig:
    """Base configuration for dataset generation."""
    H: int = 128
    W: int = 128
    num_polygons_range: Tuple[int, int] = (1, 4)
    poly_cfg: PolyConfig = field(default_factory=PolyConfig)
    spectral_cfg: SpectralConfig = field(default_factory=SpectralConfig)
    material_db_cfg: MaterialDatabaseConfig = field(default_factory=MaterialDatabaseConfig)
    alpha_flow_threshold: float = 0.5
    require_full_layers: bool = False

    # Output organization
    samples_per_camera_pair: Optional[int] = None  # None = divide evenly

    def create_flow_generator(self) -> FlowGenerator:
        """Create the flow generator for this config. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement create_flow_generator")


@dataclass
class MultiGridDatasetConfig(DatasetConfig):
    """Configuration for multi-grid flow dataset generation."""
    mg_flow_cfg: MultiGridFlowConfig = field(default_factory=MultiGridFlowConfig)

    def create_flow_generator(self) -> FlowGenerator:
        return MultiGridFlowGenerator(self.mg_flow_cfg)


@dataclass
class PerspectiveDatasetConfig(DatasetConfig):
    """Configuration for perspective/camera-motion flow dataset generation."""
    camera_motion_cfg: CameraMotionConfig = field(default_factory=CameraMotionConfig)

    def create_flow_generator(self) -> FlowGenerator:
        return PerspectiveFlowGenerator(self.camera_motion_cfg)


@dataclass
class ZeroDatasetConfig(DatasetConfig):
    """Static geometry with independently rendered spectral views."""

    def create_flow_generator(self) -> FlowGenerator:
        return ZeroFlowGenerator()
