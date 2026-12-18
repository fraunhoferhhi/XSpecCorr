# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
Core utilities for synthetic optical flow dataset generation.

Contains shared functionality for:
- RNG management
- Layer data structure and composition (updated for spectral materials)
- Warping utilities
- Occlusion/validity computation
- Translation utilities
- Flow file I/O

"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from spectral_camera import CameraPair, SpectralCamera, SpectralMaterial


# -------------------------------

# Utilities: RNG

# -------------------------------


def make_rng(seed: Optional[int]) -> np.random.Generator:
    """Create a numpy random generator with optional seed."""
    return np.random.default_rng(
        seed if seed is not None else np.random.SeedSequence().entropy
    )


# -------------------------------

# Layer structure and composition

# -------------------------------


@dataclass
class SpectralLayer:
    """
    A layer in the scene with alpha mask, texture, and spectral materials.

    Attributes:
        name: Layer identifier
        alpha: (H, W) float32 in [0, 1] - opacity mask
        texture: (H, W) float32 in [0, 1] - material mixing weight
        material1: First spectral material
        material2: Second spectral material
    """
    name: str
    alpha: np.ndarray          # (H, W) float32 in [0, 1]
    texture: np.ndarray        # (H, W) float32 in [0, 1]
    material1: SpectralMaterial
    material2: SpectralMaterial

    def rgba_for_camera(self, camera: SpectralCamera) -> np.ndarray:
        """
        Build per-layer RGBA for the requested camera.

        The RGB is computed by mixing the two materials according to the
        texture weights, then converting to the camera's spectral response.

        Args:
            camera: SpectralCamera to use for RGB conversion

        Returns:
            (H, W, 4) float32 in [0, 1]
        """
        # Get mixed RGB based on texture weights
        rgb = camera.mixed_materials_to_rgb(
            self.material1,
            self.material2,
            self.texture,
        )  # (H, W, 3)

        # Add alpha channel
        A = self.alpha[..., None]  # (H, W, 1)
        rgba = np.concatenate([rgb, A], axis=-1).astype(np.float32)

        return rgba


def composite_rgba_stack(
    rgba_layers: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Composite a list of RGBA layers in order (background first, topmost last).

    RGBA values assumed non-premultiplied in [0,1].

    Returns:
        comp_rgb: (H,W,3)
        comp_alpha: (H,W)
    """
    assert len(rgba_layers) >= 1
    H, W, _ = rgba_layers[0].shape
    comp_rgb = np.zeros((H, W, 3), dtype=np.float32)
    comp_a = np.zeros((H, W), dtype=np.float32)

    for rgba in rgba_layers:
        rgb = rgba[..., :3]
        a = rgba[..., 3]
        # Over operator: out = fg + (1 - af) * bg
        comp_rgb = rgb * a[..., None] + comp_rgb * (1.0 - a[..., None])
        comp_a = a + comp_a * (1.0 - a)
    return comp_rgb, comp_a


# -------------------------------

# Warping utilities

# -------------------------------


def warp_rgba_with_flow_B2A(
    rgba_A: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    border_mode=cv2.BORDER_CONSTANT,
) -> np.ndarray:
    """
    Warp RGBA image from time A to time B using backward flow.

    Args:
        rgba_A: (H,W,4) source at time A
        U, V: (H,W) backward flow defined at time B: for pixel (x,y) in B,
              sample A at (x+U, y+V)

    Returns:
        rgba_B: (H,W,4)
    """
    H, W, _ = rgba_A.shape
    X, Y = np.meshgrid(
        np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
    )
    mapx = X + U
    mapy = Y + V
    rgba_B = cv2.remap(
        rgba_A,
        mapx,
        mapy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0,
    )
    return rgba_B


def clamp_flow_inbounds(
    U: np.ndarray, V: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Clamp (U,V) so that remap (x+U, y+V) stays inside the image bounds.
    """
    H, W = U.shape
    X, Y = np.meshgrid(
        np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
    )
    Uc = np.clip(U, -X, (W - 1) - X)
    Vc = np.clip(V, -Y, (H - 1) - Y)
    return Uc, Vc


# -------------------------------

# Occlusion utilities

# -------------------------------


def topmost_layer_index_map(
    rgba_layers: List[np.ndarray], alpha_threshold: float
) -> np.ndarray:
    """
    Return the topmost visible layer index per pixel.

    Args:
        rgba_layers: list of (H,W,4) float32 in [0,1]
        alpha_threshold: pixels with alpha > threshold are considered visible

    Returns:
        idx: (H,W) int32, index of the topmost visible layer; default 0 (background)
    """
    assert len(rgba_layers) >= 1
    H, W, _ = rgba_layers[0].shape
    idx = np.zeros((H, W), dtype=np.int32)
    for i, rgba in enumerate(rgba_layers):
        mask = rgba[..., 3] > float(alpha_threshold)
        idx[mask] = i  # Later layers overwrite earlier -> topmost semantics
    return idx


def build_visible_flow_and_valid_mask(
    rgba_A_layers: List[np.ndarray],
    rgba_B_layers: List[np.ndarray],
    U_layers: List[np.ndarray],
    V_layers: List[np.ndarray],
    alpha_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the per-pixel visible backward flow (B->A) and a validity mask.

    Validity criterion:
      For each pixel (x,y) at time B:
        - Take the flow of the topmost visible layer at B (based on alpha > threshold).
        - Map to source coord in A: (xs, ys) = (x + U_vis, y + V_vis).
        - If (xs,ys) is in bounds AND the topmost visible layer at (xs,ys) in A

          equals the B topmost layer, then the flow is valid; otherwise invalid.

    Returns:
        U_vis: (H,W) float32
        V_vis: (H,W) float32
        valid_mask: (H,W) uint8 in {0,255}
        idx_B_top: (H,W) int32 (topmost visible layer index at B)
    """
    assert (
        len(rgba_A_layers)
        == len(rgba_B_layers)
        == len(U_layers)
        == len(V_layers)
    )
    H, W, _ = rgba_A_layers[0].shape

    # 1) Topmost visible layer index at B
    idx_B_top = topmost_layer_index_map(rgba_B_layers, alpha_threshold)

    # 2) Build visible flow by selecting layer flow at topmost pixels
    U_vis = np.zeros((H, W), dtype=np.float32)
    V_vis = np.zeros((H, W), dtype=np.float32)
    for i in range(len(rgba_B_layers)):
        mask = rgba_B_layers[i][..., 3] > float(alpha_threshold)
        U_vis[mask] = U_layers[i][mask]
        V_vis[mask] = V_layers[i][mask]

    # 3) Backward map coordinates
    X, Y = np.meshgrid(
        np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
    )
    mapx = X + U_vis
    mapy = Y + V_vis

    inbounds = (
        (mapx >= 0.0) & (mapx <= (W - 1)) & (mapy >= 0.0) & (mapy <= (H - 1))
    )

    # 4) Sample the topmost visible layer index at the source coordinates in A
    idx_A_src = np.full((H, W), -1, dtype=np.int32)
    for i in range(len(rgba_A_layers)):
        alpha_A_i = rgba_A_layers[i][..., 3]
        alpha_sample = cv2.remap(
            alpha_A_i,
            mapx,
            mapy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        mask_i = alpha_sample > float(alpha_threshold)
        idx_A_src[mask_i] = i

    # 5) Valid if inbounds and layer-consistent
    has_B_layer = np.zeros((H, W), dtype=bool)
    for layer in rgba_B_layers:
        has_B_layer |= layer[..., 3] > float(alpha_threshold)
    valid = inbounds & has_B_layer & (idx_A_src >= 0) & (idx_A_src == idx_B_top)

    valid_mask = np.zeros((H, W), dtype=np.uint8)
    valid_mask[valid] = 255

    return U_vis, V_vis, valid_mask, idx_B_top


# -------------------------------

# Translation utilities

# -------------------------------


def warp_translate_2d(
    arr: np.ndarray,
    tx: float,
    ty: float,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: float = 0.0,
) -> np.ndarray:
    """
    Translate a 2D float32 array by (tx, ty) using OpenCV warpAffine.

    Positive tx moves right, positive ty moves down.
    """
    H, W = arr.shape
    M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
    out = cv2.warpAffine(
        arr,
        M,
        (W, H),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(border_value),
    )
    return out.astype(np.float32)


def translate_mask_and_texture_with_cap(
    rng: np.random.Generator,
    alpha: np.ndarray,
    texture: np.ndarray,
    max_outside_frac: float,
    max_tries: int = 100,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Randomly translate alpha and texture together with bounded outside area.

    Uses rejection sampling with a safe fallback via scaling the translation vector.

    Returns:
        alpha_t, texture_t, tx_final, ty_final, outside_frac
    """
    H, W = alpha.shape
    assert texture.shape == alpha.shape
    area = float(np.sum(alpha))
    if area <= 1e-6:
        return alpha, texture, 0.0, 0.0, 0.0

    def outside_fraction_for(tx: float, ty: float) -> Tuple[float, float]:
        alpha_try = warp_translate_2d(
            alpha, tx, ty, interpolation=cv2.INTER_LINEAR, border_value=0.0
        )
        area_in = float(np.sum(alpha_try))
        outside = max(0.0, 1.0 - (area_in / area))
        return outside, area_in

    tx_try = 0.0
    ty_try = 0.0
    outside = 0.0
    accepted = False

    for _ in range(max_tries):
        tx_try = float(rng.uniform(-W, W))
        ty_try = float(rng.uniform(-H, H))
        outside, _ = outside_fraction_for(tx_try, ty_try)
        if outside <= max_outside_frac:
            accepted = True
            break

    if not accepted:
        # Fallback: scale translation vector via bisection
        lo, hi = 0.0, 1.0
        best_s = 0.0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            outside_mid, _ = outside_fraction_for(tx_try * mid, ty_try * mid)
            if outside_mid <= max_outside_frac:
                best_s = mid
                lo = mid
            else:
                hi = mid
        tx_try *= best_s
        ty_try *= best_s
        outside, _ = outside_fraction_for(tx_try, ty_try)

    alpha_t = warp_translate_2d(
        alpha, tx_try, ty_try, interpolation=cv2.INTER_LINEAR, border_value=0.0
    )
    texture_t = warp_translate_2d(
        texture, tx_try, ty_try, interpolation=cv2.INTER_LINEAR, border_value=0.0
    )

    return alpha_t, texture_t, float(tx_try), float(ty_try), float(outside)


# -------------------------------

# Flow file I/O (.flo format)

# -------------------------------


def write_flow_flo(flow: np.ndarray, valid_mask: np.ndarray, filepath: Path):
    """
    Write optical flow to a .flo file with occlusion/validity information.

    The .flo format stores flow as:
      - Magic number: 202021.25 (float32)
      - Width (int32)
      - Height (int32)
      - Flow data: (H, W, 2) float32 array [u, v]

    For occluded/invalid pixels, flow is set to 2e9.
    """
    H, W = flow.shape[:2]
    assert flow.shape == (H, W, 2), f"Flow must be (H, W, 2), got {flow.shape}"
    assert valid_mask.shape == (H, W), f"Valid mask must be (H, W), got {valid_mask.shape}"

    flow_out = flow.copy()
    invalid_mask = valid_mask == 0
    flow_out[invalid_mask] = 2.0e9

    with open(filepath, "wb") as f:
        np.array([202021.25], dtype="<f4").tofile(f)
        np.array([W, H], dtype="<i4").tofile(f)
        flow_out.astype("<f4").tofile(f)


def read_flow_flo(filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read optical flow from a .flo file.

    Returns:
        flow: (H, W, 2) float32 array
        valid_mask: (H, W) uint8 array where 255 = valid, 0 = invalid
    """
    with open(filepath, "rb") as f:
        header = np.fromfile(f, dtype="<f4", count=1)
        dims = np.fromfile(f, dtype="<i4", count=2)
        if header.size != 1 or header[0] != 202021.25 or dims.size != 2:
            raise ValueError("Invalid .flo header")
        W, H = map(int, dims)
        if W <= 0 or H <= 0:
            raise ValueError("Invalid .flo dimensions")
        payload = f.read()
        if len(payload) != W * H * 8:
            raise ValueError("Invalid .flo payload length")
        flow = np.frombuffer(payload, dtype="<f4").reshape(H, W, 2).copy()

    valid_mask = np.ones((H, W), dtype=np.uint8) * 255
    invalid = (~np.isfinite(flow).all(axis=-1)) | np.any(np.abs(flow) >= 1e9, axis=-1)
    valid_mask[invalid] = 0

    return flow, valid_mask
