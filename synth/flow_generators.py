# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Flow generation strategies for synthetic optical flow datasets.

Contains:
- MultiGrid flow: smooth displacement fields via bilinear control grids
- Perspective flow: camera-motion based parallax effects

"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import clamp_flow_inbounds


# -------------------------------

# Abstract base for flow generators

# -------------------------------


class FlowGenerator(ABC):
    """Abstract base class for flow generation strategies."""

    @abstractmethod
    def generate_flows(
        self,
        rng: np.random.Generator,
        H: int,
        W: int,
        num_layers: int,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], dict]:
        """
        Generate per-layer backward flow fields (B->A).

        Args:
            rng: Random number generator
            H: Image height
            W: Image width
            num_layers: Number of layers (including background at index 0)

        Returns:
            U_layers: List of (H,W) float32 arrays for horizontal flow
            V_layers: List of (H,W) float32 arrays for vertical flow
            info: Dict with additional information about the generated flows
        """
        pass


# -------------------------------

# Multi-grid flow generation

# -------------------------------


@dataclass
class MultiGridFlowConfig:
    """
    Configuration for multi-grid bilinear flow generation.

    Attributes:
        grids: Mapping from grid size (n_ctrl) to amplitude as fraction of image diagonal
        background_grid: (grid_size, amplitude_frac) for background layer only
        warp_prob: Probability that a layer has any non-zero flow
    """
    grids: Dict[int, float] = field(default_factory=dict)
    background_grid: Tuple[int, float] = field(default_factory=lambda: (2, 0.1))
    warp_prob: float = 1.0


def _make_grid_displacement(
    rng: np.random.Generator,
    H: int,
    W: int,
    n_ctrl: int,
    amp: float,
    clamp_in_bounds: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a bilinear displacement field from a coarse control grid.

    Args:
        rng: Random number generator
        H, W: Image dimensions
        n_ctrl: Number of control points per dimension
        amp: Maximum displacement amplitude in pixels
        clamp_in_bounds: If True, clip displacements at boundaries

    Returns:
        U, V: (H, W) displacement fields
    """
    ys = np.linspace(0, H - 1, n_ctrl, dtype=np.float32)
    xs = np.linspace(0, W - 1, n_ctrl, dtype=np.float32)
    Xc, Yc = np.meshgrid(xs, ys)

    Uc = rng.uniform(-amp, amp, size=(n_ctrl, n_ctrl)).astype(np.float32)
    Vc = rng.uniform(-amp, amp, size=(n_ctrl, n_ctrl)).astype(np.float32)

    if clamp_in_bounds:
        Uc = np.clip(Uc, -Xc, (W - 1) - Xc)
        Vc = np.clip(Vc, -Yc, (H - 1) - Yc)

    U = cv2.resize(Uc, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    V = cv2.resize(Vc, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return U, V


def make_multigrid_flow(
    rng: np.random.Generator,
    H: int,
    W: int,
    cfg: MultiGridFlowConfig,
    is_background: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """
    Create a smooth displacement field by summing several bilinear grid fields.

    Args:
        rng: Random number generator
        H, W: Image dimensions
        cfg: MultiGridFlowConfig with grid specifications
        is_background: If True, use background_grid; otherwise use grids

    Returns:
        U, V: Flow fields (H, W)
        grids_cfg: List of grid configurations used
    """
    U = np.zeros((H, W), dtype=np.float32)
    V = np.zeros((H, W), dtype=np.float32)
    grids_cfg = []

    if rng.random() >= cfg.warp_prob:
        return U, V, grids_cfg

    grids_to_use = (
        {cfg.background_grid[0]: cfg.background_grid[1]}
        if (is_background and cfg.background_grid)
        else cfg.grids
    )

    diagonal = np.sqrt(H**2 + W**2)

    for n_ctrl in sorted(grids_to_use.keys()):
        amp_frac = grids_to_use[n_ctrl]
        amp = amp_frac * diagonal

        gridU, gridV = _make_grid_displacement(
            rng, H, W, int(n_ctrl), float(amp), clamp_in_bounds=is_background
        )
        U += gridU
        V += gridV
        grids_cfg.append({
            "n_ctrl": int(n_ctrl),
            "amp": float(amp),
            "amp_frac": float(amp_frac),
        })

    return U, V, grids_cfg


class MultiGridFlowGenerator(FlowGenerator):
    """Flow generator using multi-grid bilinear displacement fields."""

    def __init__(self, config: MultiGridFlowConfig):
        self.config = config

    def generate_flows(
        self,
        rng: np.random.Generator,
        H: int,
        W: int,
        num_layers: int,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], dict]:
        U_layers: List[np.ndarray] = []
        V_layers: List[np.ndarray] = []
        all_grids_cfg = []

        for i in range(num_layers):
            is_bg = (i == 0)
            U, V, grids_cfg = make_multigrid_flow(
                rng, H, W, self.config, is_background=is_bg
            )
            if is_bg:
                U, V = clamp_flow_inbounds(U, V)

            U_layers.append(U)
            V_layers.append(V)
            all_grids_cfg.append(grids_cfg)

        info = {"grids_per_layer": all_grids_cfg}
        return U_layers, V_layers, info


# -------------------------------

# Perspective/camera-motion flow generation

# -------------------------------


@dataclass
class CameraMotionConfig:
    """
    Configuration for camera-translation based motion model.

    Attributes:
        mag_range_frac: Magnitude of camera translation (A->B) as fraction of image diagonal
        camera_to_nearest_range: Distance from camera to nearest polygon layer (depth units)
        inter_object_depth_range: Per-layer depth offset between consecutive layers
    """
    mag_range_frac: Tuple[float, float] = (0.0, 0.05)
    camera_to_nearest_range: Tuple[float, float] = (1.0, 5.0)
    inter_object_depth_range: Tuple[float, float] = (0.0, 1.0)


def build_camera_motion_flows(
    rng: np.random.Generator,
    H: int,
    W: int,
    num_layers: int,
    cam_cfg: CameraMotionConfig,
) -> Tuple[List[np.ndarray], List[np.ndarray], dict]:
    """
    Construct per-layer backward flow fields based on camera translation and parallax.

    Conventions:
      - Layer index 0 is background (static, zero flow)
      - Layers 1..num_layers-1 are polygons ordered back-to-front
      - Layer (num_layers-1) is the visually topmost (nearest) polygon

    Motion model:
      - For a layer with depth z, focus depth z_f, camera depth z_c=0:

        flow_B2A = camera_motion * ((z_f - z) / (z_f - z_c))
      - Focus layer has zero flow (no apparent motion)
      - Background is always static (zero flow)

    Returns:
        U_layers, V_layers: Lists of (H,W) float32 flow arrays
        info: Dict with camera_motion, depths, focus_layer_index
    """
    U_layers: List[np.ndarray] = []
    V_layers: List[np.ndarray] = []

    # Background: zero flow
    U_layers.append(np.zeros((H, W), dtype=np.float32))
    V_layers.append(np.zeros((H, W), dtype=np.float32))

    n_polys = num_layers - 1
    depths = np.zeros(num_layers, dtype=np.float32)

    if n_polys <= 0:
        info = {
            "camera_motion": np.array([0.0, 0.0], dtype=np.float32),
            "depths": depths,
            "focus_layer_index": None,
        }
        return U_layers, V_layers, info

    # Depth assignment
    camera_depth = 0.0
    top_layer_idx = num_layers - 1

    nearest_depth = float(rng.uniform(
        cam_cfg.camera_to_nearest_range[0],
        cam_cfg.camera_to_nearest_range[1],
    ))
    depths[top_layer_idx] = nearest_depth

    # Deeper layers: accumulate random offsets
    for i in range(top_layer_idx - 1, 0, -1):
        dz = float(rng.uniform(
            cam_cfg.inter_object_depth_range[0],
            cam_cfg.inter_object_depth_range[1],
        ))
        depths[i] = depths[i + 1] + dz

    # Choose focus layer among polygon layers
    focus_layer_index = int(rng.integers(1, num_layers))
    focus_depth = float(depths[focus_layer_index])

    # Sample camera translation
    diagonal = float(np.sqrt(H * H + W * W))
    mag_frac = float(rng.uniform(
        cam_cfg.mag_range_frac[0],
        cam_cfg.mag_range_frac[1],
    ))
    mag = mag_frac * diagonal
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    camera_motion = np.array(
        [mag * np.cos(theta), mag * np.sin(theta)], dtype=np.float32
    )

    denom = focus_depth - camera_depth
    if abs(denom) < 1e-6:
        denom = 1e-6

    # Build constant B->A flow field for each polygon layer
    for layer_idx in range(1, num_layers):
        z = float(depths[layer_idx])
        factor = (focus_depth - z) / denom
        flow_vec = camera_motion * factor
        U = np.full((H, W), flow_vec[0], dtype=np.float32)
        V = np.full((H, W), flow_vec[1], dtype=np.float32)
        U_layers.append(U)
        V_layers.append(V)

    info = {
        "camera_motion": camera_motion,
        "depths": depths,
        "focus_layer_index": focus_layer_index,
    }
    return U_layers, V_layers, info


class PerspectiveFlowGenerator(FlowGenerator):
    """Flow generator using camera-motion based parallax effects."""

    def __init__(self, config: CameraMotionConfig):
        self.config = config

    def generate_flows(
        self,
        rng: np.random.Generator,
        H: int,
        W: int,
        num_layers: int,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], dict]:
        return build_camera_motion_flows(rng, H, W, num_layers, self.config)


class ZeroFlowGenerator(FlowGenerator):
    """Return zero displacement for every layer of a static scene."""

    def generate_flows(self, rng, H, W, num_layers):
        return (
            [np.zeros((H, W), dtype=np.float32) for _ in range(num_layers)],
            [np.zeros((H, W), dtype=np.float32) for _ in range(num_layers)],
            {"flow_type": "zero"},
        )
