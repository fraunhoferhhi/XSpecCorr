# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Spectral bands, cameras, and material handling for multi-spectral optical flow.

Defines wavelength bands (UV, Visible, NIR, SWIR, MWIR, LWIR), camera models
that capture specific bands, and spectral material representation.

Supports:
- BGR ordering (B=low wavelengths, R=high wavelengths)
- Grayscale mode
- Random camera pair generation

"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class BandType(Enum):
    """Enumeration of spectral band types."""
    UV = "UV"
    VISIBLE = "Visible"
    NIR = "NIR"
    SWIR = "SWIR"
    MWIR = "MWIR"
    LWIR = "LWIR"
    CUSTOM = "Custom"  # For arbitrary ranges


class ChannelMode(Enum):
    """Mode for RGB channel generation from spectral range."""
    CONTIGUOUS = "contiguous"      # Channels cover full range, touching each other
    GRAYSCALE = "grayscale"        # All channels represent the same frequency range


@dataclass
class ChannelConfig:
    """
    Configuration for RGB channel mapping from spectral range.

    Attributes:
        mode: How channels are distributed across the spectral range
        bgr_wavelength_order: If True, B=low wavelengths, R=high wavelengths (like real light)
    """
    mode: ChannelMode = ChannelMode.CONTIGUOUS
    bgr_wavelength_order: bool = True  # B=blue=low wavelengths, R=red=high wavelengths

    def get_channel_ranges(
        self,
        min_nm: float,
        max_nm: float,
    ) -> List[Tuple[float, float]]:
        """
        Get the wavelength ranges for R, G, B channels.

        Returns:
            List of (min_nm, max_nm) tuples in RGB order (index 0=R, 1=G, 2=B)
        """
        if self.mode == ChannelMode.GRAYSCALE:
            # All channels use the same full range
            return [(min_nm, max_nm), (min_nm, max_nm), (min_nm, max_nm)]

        elif self.mode == ChannelMode.CONTIGUOUS:
            # Split into 3 equal touching bands
            band_edges = np.linspace(min_nm, max_nm, 4)
            # bands ordered by increasing wavelength
            bands_by_wavelength = [
                (band_edges[i], band_edges[i + 1])
                for i in range(3)
            ]

        else:
            raise ValueError(f"Unknown channel mode: {self.mode}")

        if self.bgr_wavelength_order:
            # B = low wavelengths (index 2 in RGB), R = high wavelengths (index 0 in RGB)
            # bands_by_wavelength[0] is lowest -> B
            # bands_by_wavelength[2] is highest -> R
            return [bands_by_wavelength[2], bands_by_wavelength[1], bands_by_wavelength[0]]
        else:
            # R = low wavelengths, B = high wavelengths (inverse of natural)
            return bands_by_wavelength


# Default channel config

DEFAULT_CHANNEL_CONFIG = ChannelConfig(
    mode=ChannelMode.CONTIGUOUS,
    bgr_wavelength_order=True,
)


@dataclass(frozen=True)
class SpectralBandDefinition:
    """
    Definition of a spectral band with nominal wavelength range.

    Attributes:
        band_type: The type of band (UV, Visible, etc.)
        nominal_min_nm: Nominal minimum wavelength in nanometers
        nominal_max_nm: Nominal maximum wavelength in nanometers
    """
    band_type: BandType
    nominal_min_nm: float
    nominal_max_nm: float

    @property
    def bandwidth_nm(self) -> float:
        """Total bandwidth in nanometers."""
        return self.nominal_max_nm - self.nominal_min_nm

    def get_variable_range(
        self,
        rng: Optional[np.random.Generator] = None,
        variability_frac: float = 0.2,
    ) -> Tuple[float, float]:
        """
        Get wavelength range with random variability applied to bounds.

        Args:
            rng: Random generator. If None, returns nominal range.
            variability_frac: Fraction of bandwidth for bound variability (default 20%)

        Returns:
            (min_nm, max_nm) tuple with variability applied
        """
        if rng is None:
            return self.nominal_min_nm, self.nominal_max_nm

        delta = self.bandwidth_nm * variability_frac

        # Apply variability to each bound independently
        min_offset = rng.uniform(-delta, delta)
        max_offset = rng.uniform(-delta, delta)

        min_nm = self.nominal_min_nm + min_offset
        max_nm = self.nominal_max_nm + max_offset

        # Ensure min < max with reasonable gap
        if min_nm >= max_nm - 10:
            min_nm, max_nm = self.nominal_min_nm, self.nominal_max_nm

        return min_nm, max_nm


# Predefined spectral band definitions

SPECTRAL_BANDS: Dict[BandType, SpectralBandDefinition] = {
    BandType.UV: SpectralBandDefinition(BandType.UV, 200, 400),
    BandType.VISIBLE: SpectralBandDefinition(BandType.VISIBLE, 400, 700),
    BandType.NIR: SpectralBandDefinition(BandType.NIR, 700, 1000),
    BandType.SWIR: SpectralBandDefinition(BandType.SWIR, 1000, 2500),
    BandType.MWIR: SpectralBandDefinition(BandType.MWIR, 2500, 6000),
    BandType.LWIR: SpectralBandDefinition(BandType.LWIR, 6000, 12000),
}


@dataclass
class SpectralMaterial:
    """
    A material with measured spectral reflectance.

    Attributes:
        sample_id: Unique identifier from the database
        description: Human-readable description
        wavelengths_nm: Array of wavelengths in nanometers
        reflectances: Array of reflectance values [0, 1]
        chapter: Chapter/category this material belongs to
    """
    sample_id: str
    description: str
    wavelengths_nm: np.ndarray
    reflectances: np.ndarray
    chapter: str = ""

    # Cached RGB values per (min_nm, max_nm, channel_config_hash)
    _rgb_cache: Dict[tuple, np.ndarray] = field(
        default_factory=dict, repr=False
    )

    def __post_init__(self):
        """Ensure arrays are numpy and sorted by wavelength."""
        self.wavelengths_nm = np.asarray(self.wavelengths_nm, dtype=np.float64)
        self.reflectances = np.asarray(self.reflectances, dtype=np.float64)

        # Sort by wavelength if needed
        sort_idx = np.argsort(self.wavelengths_nm)
        self.wavelengths_nm = self.wavelengths_nm[sort_idx]
        self.reflectances = self.reflectances[sort_idx]

        # Clip reflectances to valid range
        self.reflectances = np.clip(self.reflectances, 0.0, 1.0)

    @property
    def min_wavelength_nm(self) -> float:
        """Minimum wavelength covered by this material."""
        return float(self.wavelengths_nm[0]) if len(self.wavelengths_nm) > 0 else np.inf

    @property
    def max_wavelength_nm(self) -> float:
        """Maximum wavelength covered by this material."""
        return float(self.wavelengths_nm[-1]) if len(self.wavelengths_nm) > 0 else -np.inf

    def covers_range(
        self,
        min_nm: float,
        max_nm: float,
        min_coverage_frac: float = 0.8,
    ) -> bool:
        """
        Check if material covers sufficient portion of the specified range.

        Args:
            min_nm: Minimum wavelength of required range
            max_nm: Maximum wavelength of required range
            min_coverage_frac: Minimum fraction of range that must be covered

        Returns:
            True if material covers at least min_coverage_frac of the range
        """
        if len(self.wavelengths_nm) == 0:
            return False

        # Find wavelengths within the requested range
        in_range_mask = (
            (self.wavelengths_nm >= min_nm) &
            (self.wavelengths_nm <= max_nm)
        )

        if not np.any(in_range_mask):
            return False

        # Calculate actual coverage
        wavelengths_in_range = self.wavelengths_nm[in_range_mask]
        actual_min = wavelengths_in_range.min()
        actual_max = wavelengths_in_range.max()

        required_bandwidth = max_nm - min_nm
        if required_bandwidth <= 0:
            return False

        actual_coverage = (actual_max - actual_min) / required_bandwidth
        return actual_coverage >= min_coverage_frac

    def get_reflectance_in_range(
        self,
        min_nm: float,
        max_nm: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get wavelengths and reflectances within the specified range.

        Returns:
            (wavelengths, reflectances) arrays cropped to range
        """
        mask = (self.wavelengths_nm >= min_nm) & (self.wavelengths_nm <= max_nm)
        return self.wavelengths_nm[mask], self.reflectances[mask]

    def _compute_mean_reflectance_in_band(
        self,
        band_min: float,
        band_max: float,
    ) -> float:
        """Compute mean reflectance in a wavelength band."""
        wavelengths, reflectances = self.get_reflectance_in_range(band_min, band_max)
        if len(wavelengths) == 0:
            return 0.0
        return float(np.mean(reflectances))


    def compute_rgb_for_range(
        self,
        min_nm: float,
        max_nm: float,
        channel_config: Optional[ChannelConfig] = None,
        apply_gamma: bool = False,
        gamma: float = 2.2,
    ) -> np.ndarray:
        if channel_config is None:
            channel_config = DEFAULT_CHANNEL_CONFIG

        channel_ranges = channel_config.get_channel_ranges(min_nm, max_nm)

        rgb = np.zeros(3, dtype=np.float32)
        for i, (band_min, band_max) in enumerate(channel_ranges):
            rgb[i] = self._compute_mean_reflectance_in_band(band_min, band_max)

        # Apply display gamma
        if apply_gamma:
            rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.0 / gamma)

        rgb = np.clip(rgb, 0.0, 1.0)
        return rgb


@dataclass
class SpectralCamera:
    """
    A camera that captures a specific spectral band.

    The camera's actual wavelength range can have variability applied
    to the nominal band limits.

    Attributes:
        band_definition: The spectral band this camera captures
        variability_frac: Fraction of bandwidth for bound variability
        channel_config: Configuration for RGB channel generation
        min_nm: Actual minimum wavelength (set after initialization)
        max_nm: Actual maximum wavelength (set after initialization)
    """
    band_definition: SpectralBandDefinition
    variability_frac: float = 0.2
    channel_config: ChannelConfig = field(default_factory=ChannelConfig)
    min_nm: Optional[float] = None
    max_nm: Optional[float] = None

    @classmethod
    def from_band_type(
        cls,
        band_type: BandType,
        variability_frac: float = 0.2,
        channel_config: Optional[ChannelConfig] = None,
    ) -> "SpectralCamera":
        """Create a camera from a band type."""
        return cls(
            band_definition=SPECTRAL_BANDS[band_type],
            variability_frac=variability_frac,
            channel_config=channel_config or ChannelConfig(),
        )

    @classmethod
    def from_custom_range(
        cls,
        min_nm: float,
        max_nm: float,
        variability_frac: float = 0.2,
        channel_config: Optional[ChannelConfig] = None,
    ) -> "SpectralCamera":
        """Create a camera from a custom wavelength range."""
        band_def = SpectralBandDefinition(BandType.CUSTOM, min_nm, max_nm)
        return cls(
            band_definition=band_def,
            variability_frac=variability_frac,
            channel_config=channel_config or ChannelConfig(),
        )

    def initialize(self, rng: np.random.Generator) -> None:
        """
        Initialize the camera's actual wavelength range with variability.

        Must be called before using the camera for RGB conversion.
        """
        self.min_nm, self.max_nm = self.band_definition.get_variable_range(
            rng=rng,
            variability_frac=self.variability_frac,
        )

    def set_range(self, min_nm: float, max_nm: float) -> None:
        """Manually set the wavelength range (bypassing variability)."""
        self.min_nm = min_nm
        self.max_nm = max_nm

    @property
    def is_initialized(self) -> bool:
        """Check if camera has been initialized with actual range."""
        return self.min_nm is not None and self.max_nm is not None

    def get_range(self) -> Tuple[float, float]:
        """Get the camera's wavelength range. Must be initialized first."""
        if not self.is_initialized:
            raise RuntimeError("Camera not initialized. Call initialize() first.")
        return self.min_nm, self.max_nm

    def material_to_rgb(self, material: SpectralMaterial) -> np.ndarray:
        """
        Convert a material's spectrum to RGB for this camera.

        Args:
            material: SpectralMaterial to convert

        Returns:
            (3,) array of [R, G, B] values in [0, 1]
        """
        if not self.is_initialized:
            raise RuntimeError("Camera not initialized. Call initialize() first.")
        return material.compute_rgb_for_range(
            self.min_nm,
            self.max_nm,
            self.channel_config,
        )

    def mixed_materials_to_rgb(
        self,
        material1: SpectralMaterial,
        material2: SpectralMaterial,
        weight: np.ndarray,
    ) -> np.ndarray:
        """
        Convert mixed materials to RGB image for this camera.

        The mixing is: mixed = weight * material1 + (1 - weight) * material2

        Due to linearity of averaging:
            RGB(mixed) = weight * RGB(mat1) + (1 - weight) * RGB(mat2)

        Args:
            material1: First material
            material2: Second material
            weight: (H, W) array of weights in [0, 1]

        Returns:
            (H, W, 3) array of RGB values in [0, 1]
        """
        rgb1 = self.material_to_rgb(material1)  # (3,)
        rgb2 = self.material_to_rgb(material2)  # (3,)

        # Expand weight for broadcasting: (H, W, 1)
        w = weight[..., None]

        # Mix: (H, W, 3)
        mixed_rgb = w * rgb1[None, None, :] + (1.0 - w) * rgb2[None, None, :]

        return mixed_rgb.astype(np.float32)

    def get_channel_info(self) -> str:
        """Get human-readable channel information."""
        if not self.is_initialized:
            return "Not initialized"

        ranges = self.channel_config.get_channel_ranges(self.min_nm, self.max_nm)
        mode_str = self.channel_config.mode.value
        order_str = "BGR" if self.channel_config.bgr_wavelength_order else "RGB"

        return (
            f"{mode_str} ({order_str}): "
            f"R=[{ranges[0][0]:.0f}-{ranges[0][1]:.0f}nm], "
            f"G=[{ranges[1][0]:.0f}-{ranges[1][1]:.0f}nm], "
            f"B=[{ranges[2][0]:.0f}-{ranges[2][1]:.0f}nm]"
        )


@dataclass
class CameraPair:
    """
    A pair of cameras for the 'from' and 'to' images.

    Defines the spectral configuration for a dataset where img_from
    and img_to may capture different spectral bands.
    """
    camera_from: SpectralCamera
    camera_to: SpectralCamera
    name: str = ""  # Optional name/identifier for this pair

    @classmethod
    def from_band_types(
        cls,
        band_from: BandType,
        band_to: BandType,
        variability_frac: float = 0.2,
        channel_config: Optional[ChannelConfig] = None,
        name: str = "",
    ) -> "CameraPair":
        """Create a camera pair from band types."""
        if not name:
            name = f"{band_from.value}_to_{band_to.value}"
        return cls(
            camera_from=SpectralCamera.from_band_type(
                band_from, variability_frac, channel_config
            ),
            camera_to=SpectralCamera.from_band_type(
                band_to, variability_frac, channel_config
            ),
            name=name,
        )

    @classmethod
    def from_custom_ranges(
        cls,
        range_from: Tuple[float, float],
        range_to: Tuple[float, float],
        variability_frac: float = 0.2,
        channel_config: Optional[ChannelConfig] = None,
        name: str = "",
    ) -> "CameraPair":
        """Create a camera pair from custom wavelength ranges."""
        if not name:
            name = f"{range_from[0]:.0f}-{range_from[1]:.0f}_to_{range_to[0]:.0f}-{range_to[1]:.0f}"
        return cls(
            camera_from=SpectralCamera.from_custom_range(
                range_from[0], range_from[1], variability_frac, channel_config
            ),
            camera_to=SpectralCamera.from_custom_range(
                range_to[0], range_to[1], variability_frac, channel_config
            ),
            name=name,
        )

    def initialize(self, rng: np.random.Generator) -> None:
        """Initialize both cameras with variability."""
        self.camera_from.initialize(rng)
        self.camera_to.initialize(rng)

    def get_required_wavelength_range(self) -> Tuple[float, float]:
        """
        Get the full wavelength range needed to cover both cameras.

        Returns:
            (min_nm, max_nm) covering both cameras' ranges
        """
        if not self.camera_from.is_initialized or not self.camera_to.is_initialized:
            raise RuntimeError("Cameras not initialized.")

        min_nm = min(self.camera_from.min_nm, self.camera_to.min_nm)
        max_nm = max(self.camera_from.max_nm, self.camera_to.max_nm)
        return min_nm, max_nm

    def material_covers_both(
        self,
        material: SpectralMaterial,
        min_coverage_frac: float = 0.8,
    ) -> bool:
        """Check if a material covers both cameras' ranges sufficiently."""
        covers_from = material.covers_range(
            self.camera_from.min_nm,
            self.camera_from.max_nm,
            min_coverage_frac,
        )
        covers_to = material.covers_range(
            self.camera_to.min_nm,
            self.camera_to.max_nm,
            min_coverage_frac,
        )
        return covers_from and covers_to

    def get_folder_name(self) -> str:
        """Get a filesystem-safe folder name for this camera pair."""
        return self.name.replace(" ", "_").replace("/", "-")


class CameraPairGenerator:
    """
    Generator for creating random camera pairs.

    Supports:
    - Random selection from predefined band types
    - Random custom ranges within bounds
    - Different channel modes

    """

    def __init__(
        self,
        allowed_band_types: Optional[List[BandType]] = None,
        allow_same_band: bool = False,
        custom_range_bounds: Optional[Tuple[float, float]] = None,
        use_custom_ranges: bool = False,
        variability_frac: float = 0.2,
        channel_modes: Optional[List[ChannelMode]] = None,
        bgr_ordering: bool = True,
    ):
        """
        Initialize the camera pair generator.

        Args:
            allowed_band_types: List of band types to choose from
            allow_same_band: Whether both cameras can use the same band type
            custom_range_bounds: (min_nm, max_nm) bounds for custom ranges
            use_custom_ranges: If True, generate custom ranges instead of using band types
            variability_frac: Variability fraction for band bounds
            channel_modes: List of channel modes to choose from (default: all modes)
            bgr_ordering: Whether to use BGR wavelength ordering
        """
        self.allowed_band_types = (
            [b for b in BandType if b != BandType.CUSTOM]
            if allowed_band_types is None else list(dict.fromkeys(allowed_band_types))
        )
        if not use_custom_ranges and (
            not self.allowed_band_types or
            (not allow_same_band and len(self.allowed_band_types) < 2)
        ):
            raise ValueError("Insufficient band types for the requested pairing")
        self.allow_same_band = allow_same_band
        self.custom_range_bounds = custom_range_bounds or (400, 2500)
        self.use_custom_ranges = use_custom_ranges
        self.variability_frac = variability_frac
        self.channel_modes = channel_modes or list(ChannelMode)
        self.bgr_ordering = bgr_ordering

    def _generate_channel_config(self, rng: np.random.Generator) -> ChannelConfig:
        """Generate a random channel configuration."""
        mode = rng.choice(self.channel_modes)

        return ChannelConfig(
            mode=mode,
            bgr_wavelength_order=self.bgr_ordering,
        )

    def _generate_custom_range(
        self,
        rng: np.random.Generator,
        min_bandwidth: float = 100,
    ) -> Tuple[float, float]:
        """Generate a random wavelength range within bounds."""
        total_range = self.custom_range_bounds[1] - self.custom_range_bounds[0]

        # Random bandwidth between min_bandwidth and half of total range
        max_bandwidth = total_range / 2
        bandwidth = rng.uniform(min_bandwidth, max_bandwidth)

        # Random start position
        max_start = self.custom_range_bounds[1] - bandwidth
        start = rng.uniform(self.custom_range_bounds[0], max_start)

        return (start, start + bandwidth)

    def generate(self, rng: np.random.Generator) -> CameraPair:
        """
        Generate a random camera pair.

        Args:
            rng: Random number generator

        Returns:
            Initialized CameraPair
        """
        channel_config = self._generate_channel_config(rng)

        if self.use_custom_ranges:
            # Generate two non-overlapping custom ranges
            range_from = self._generate_custom_range(rng)
            range_to = self._generate_custom_range(rng)

            pair = CameraPair.from_custom_ranges(
                range_from=range_from,
                range_to=range_to,
                variability_frac=self.variability_frac,
                channel_config=channel_config,
            )
        else:
            # Select band types
            band_from = rng.choice(self.allowed_band_types)

            if self.allow_same_band:
                band_to = rng.choice(self.allowed_band_types)
            else:
                other_bands = [b for b in self.allowed_band_types if b != band_from]
                if len(other_bands) == 0:
                    other_bands = self.allowed_band_types
                band_to = rng.choice(other_bands)

            pair = CameraPair.from_band_types(
                band_from=band_from,
                band_to=band_to,
                variability_frac=self.variability_frac,
                channel_config=channel_config,
            )

        pair.initialize(rng)
        return pair


# Common camera pair presets

def create_visible_to_nir_pair(
    variability_frac: float = 0.2,
    channel_config: Optional[ChannelConfig] = None,
) -> CameraPair:
    """Create a Visible -> NIR camera pair."""
    return CameraPair.from_band_types(
        BandType.VISIBLE, BandType.NIR, variability_frac, channel_config
    )


def create_nir_to_visible_pair(
    variability_frac: float = 0.2,
    channel_config: Optional[ChannelConfig] = None,
) -> CameraPair:
    """Create a NIR -> Visible camera pair."""
    return CameraPair.from_band_types(
        BandType.NIR, BandType.VISIBLE, variability_frac, channel_config
    )


def create_uv_to_visible_pair(
    variability_frac: float = 0.2,
    channel_config: Optional[ChannelConfig] = None,
) -> CameraPair:
    """Create a UV -> Visible camera pair."""
    return CameraPair.from_band_types(
        BandType.UV, BandType.VISIBLE, variability_frac, channel_config
    )


def create_swir_to_visible_pair(
    variability_frac: float = 0.2,
    channel_config: Optional[ChannelConfig] = None,
) -> CameraPair:
    """Create a SWIR -> Visible camera pair."""
    return CameraPair.from_band_types(
        BandType.SWIR, BandType.VISIBLE, variability_frac, channel_config
    )


def create_visible_to_swir_pair(
    variability_frac: float = 0.2,
    channel_config: Optional[ChannelConfig] = None,
) -> CameraPair:
    """Create a Visible -> SWIR camera pair."""
    return CameraPair.from_band_types(
        BandType.VISIBLE, BandType.SWIR, variability_frac, channel_config
    )

