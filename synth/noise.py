# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

import random
import time

import matplotlib.pyplot as plt
import numpy as np
from pyfastnoiselite.pyfastnoiselite import (
    CellularDistanceFunction,
    CellularReturnType,
    FastNoiseLite,
    FractalType,
    NoiseType,
)


def generate_texture(noise, width=512, height=512):
    """Generate a 2D texture using the configured noise generator."""
    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    coords = np.stack([xx.flatten(), yy.flatten()], axis=0)
    noise_values = noise.gen_from_coords(coords)
    texture = noise_values.reshape((height, width))
    return texture


def create_random_noise_config(rng: np.random.Generator):
    """Create a random noise configuration with sensible parameters.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator for deterministic generation
    """

    # Random seed
    seed = rng.integers(0, 100000)

    # Random noise type
    noise_types = [
        NoiseType.NoiseType_OpenSimplex2,
        NoiseType.NoiseType_OpenSimplex2S,
        NoiseType.NoiseType_Cellular,
        NoiseType.NoiseType_Perlin,
        NoiseType.NoiseType_ValueCubic,
        NoiseType.NoiseType_Value,
    ]
    noise_type = rng.choice(noise_types)

    # Random fractal type (but not for all noise types)
    fractal_types = [
        FractalType.FractalType_None,
        FractalType.FractalType_FBm,
        FractalType.FractalType_Ridged,
        FractalType.FractalType_PingPong,
    ]

    # Cellular noise often looks better without fractals, so bias towards None
    if noise_type == NoiseType.NoiseType_Cellular:
        fractal_type = rng.choice(
            [FractalType.FractalType_None] * 3 + fractal_types
        )
    else:
        fractal_type = rng.choice(fractal_types)

    # Random parameters with sensible ranges
    config = {
        "seed": seed,
        "noise_type": noise_type,
        "fractal_type": fractal_type,
        "frequency": rng.uniform(0.003, 0.025),
        "fractal_octaves": rng.integers(2, 8),  # 8 is exclusive, so 2-7 inclusive
        "fractal_lacunarity": rng.uniform(1.5, 3.0),
        "fractal_gain": rng.uniform(0.3, 0.7),
        "fractal_weighted_strength": rng.uniform(0.0, 0.5),
        "fractal_ping_pong_strength": rng.uniform(1.5, 3.0),
    }

    # Cellular-specific parameters
    if noise_type == NoiseType.NoiseType_Cellular:
        cellular_distance_funcs = [
            CellularDistanceFunction.CellularDistanceFunction_Euclidean,
            CellularDistanceFunction.CellularDistanceFunction_EuclideanSq,
            CellularDistanceFunction.CellularDistanceFunction_Manhattan,
            CellularDistanceFunction.CellularDistanceFunction_Hybrid,
        ]
        cellular_return_types = [
            CellularReturnType.CellularReturnType_CellValue,
            CellularReturnType.CellularReturnType_Distance,
            CellularReturnType.CellularReturnType_Distance2,
            CellularReturnType.CellularReturnType_Distance2Add,
            CellularReturnType.CellularReturnType_Distance2Sub,
            CellularReturnType.CellularReturnType_Distance2Mul,
            CellularReturnType.CellularReturnType_Distance2Div,
        ]
        config["cellular_distance_function"] = rng.choice(
            cellular_distance_funcs
        )
        config["cellular_return_type"] = rng.choice(cellular_return_types)
        config["cellular_jitter"] = rng.uniform(0.3, 1.0)

    return config


def apply_noise_config(noise, config):
    """Apply a configuration dictionary to a FastNoiseLite instance."""
    noise.seed = config["seed"]
    noise.noise_type = config["noise_type"]
    noise.fractal_type = config["fractal_type"]
    noise.frequency = config["frequency"]
    noise.fractal_octaves = config["fractal_octaves"]
    noise.fractal_lacunarity = config["fractal_lacunarity"]
    noise.fractal_gain = config["fractal_gain"]
    noise.fractal_weighted_strength = config["fractal_weighted_strength"]
    noise.fractal_ping_pong_strength = config["fractal_ping_pong_strength"]

    if "cellular_distance_function" in config:
        noise.cellular_distance_function = config["cellular_distance_function"]
        noise.cellular_return_type = config["cellular_return_type"]
        noise.cellular_jitter = config["cellular_jitter"]


def _mean_after_transform(c_flat, k):
    # f(k) = mean(1 - exp(-k * c))
    return 1.0 - np.exp(-k * c_flat).mean()


def _find_k_for_target_mean(c, target_mean, tol=1e-8, max_iter=10, k_max=1e6):
    """
    Solve for k >= 0 such that mean(1 - exp(-k*c)) = target_mean.
    Uses a bracketed bisection search for robustness.

    Returns k (float).
    """
    c = np.asarray(c, dtype=np.float64)
    c_flat = c.ravel()

    # Trivial/edge cases
    if target_mean <= 0:
        return 0.0
    if not np.any(c_flat > 0):
        # combined is identically zero -> only achievable mean is 0
        return 0.0

    nonzero_fraction = np.count_nonzero(c_flat) / c_flat.size
    if target_mean > nonzero_fraction:
        # No solution exists; f(k) <= nonzero_fraction for all k
        import warnings
        warnings.warn(
            f"Target mean {target_mean:.6f} exceeds the maximum attainable "
            f"{nonzero_fraction:.6f} with y=1-exp(-k*x). Will saturate at large k."
        )
        # We keep target_mean as-is; the search below will hit k_max and get as close as possible.

    # Bracket: f(0)=0, so lower bound is 0.
    lo = 0.0

    # Heuristic initial upper bound using E[c] approximation:
    # If 1 - exp(-k*E[c]) ≈ target_mean => k ≈ -ln(1 - target_mean)/E[c]
    mean_c = c_flat.mean()
    hi = -np.log(max(1e-15, 1.0 - target_mean)) / max(mean_c, 1e-15)
    if not np.isfinite(hi) or hi <= 0:
        hi = 1.0

    f_hi = _mean_after_transform(c_flat, hi)
    expand_its = 0
    while f_hi < target_mean and hi < k_max and expand_its < 60:
        hi = min(hi * 2.0, k_max)
        f_hi = _mean_after_transform(c_flat, hi)
        expand_its += 1
    # If still f_hi < target_mean, we are at k_max; bisection will converge to the best attainable.

    # Bisection
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = _mean_after_transform(c_flat, mid)
        if abs(f_mid - target_mean) <= tol:
            return mid
        if f_mid < target_mean:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def combine_with_exp_squash(
    layers, tol=1e-8, max_iter=60, k_max=1e6, return_k=False
):
    """


    - Multiplies all layers elementwise.
    - Computes target_mean = mean of means of individual layers.


    - Finds k such that mean(1 - exp(-k * combined)) ~= target_mean (if feasible).
    - Applies the transform and returns the result (and k if requested).

    Parameters:
      layers: list/tuple of numpy arrays with same shape, values in [0, 1]
      tol: absolute tolerance on the mean match
      max_iter: max iterations for bisection
      k_max: maximum k used when bracketing/giving up
      return_k: if True, also return the chosen k

    Returns:
      out (and k if return_k=True)
    """
    layers = [np.asarray(L, dtype=np.float64) for L in layers]
    combined = layers[0].copy()
    for L in layers[1:]:
        combined *= L

    # Target mean is the mean of the means of the individual layers
    target_mean = np.mean([L.mean() for L in layers])

    k = _find_k_for_target_mean(
        combined, target_mean, tol=tol, max_iter=max_iter, k_max=k_max
    )
    out = 1.0 - np.exp(-k * combined)

    # Numerical safety (not strictly necessary, but harmless)
    out = np.clip(out, 0.0, 1.0)

    return (out, k) if return_k else out


def generate_random_texture(
    rng: np.random.Generator,
    width: int = 512,
    height: int = 512
) -> tuple[np.ndarray, list[dict[str, any]], int]:
    """Generate a random texture, sometimes combining multiple noise layers.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator for deterministic generation
    width : int, default=512
        Width of the texture in pixels
    height : int, default=512
        Height of the texture in pixels

    Returns
    -------
    texture : np.ndarray
        2D array of shape (height, width) with float values in range [0, 1]
    configs : list[dict[str, any]]
        List of configuration dictionaries, one per noise layer
    num_layers : int
        Number of noise layers combined (1, 2, or 3)
    """

    # Decide how many noise layers to combine (1, 2, or 3)
    num_layers = rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])

    layers = []
    configs = []

    for i in range(num_layers):
        config = create_random_noise_config(rng)
        configs.append(config)

        noise = FastNoiseLite()
        apply_noise_config(noise, config)

        texture = generate_texture(noise, width, height)

        # Min-max normalization
        texture = (texture - np.min(texture)) / (
            np.max(texture) - np.min(texture)
        )

        if rng.integers(0, 2) == 1:
            texture = 1 - texture
        layers.append(texture)

    # Combine layers by multiplication
    if num_layers == 1:
        texture = layers[0]
    else:
        texture = combine_with_exp_squash(layers)
        texture = np.clip(texture, 0, 1)

    # Normalize to [0, 1]
    texture_min = np.min(texture)
    texture_max = np.max(texture)
    assert 0.0 <= texture_min <= texture_max <= 1.0

    return texture, configs, num_layers


def format_config_string(configs, num_layers):
    """Format configuration information as a readable string."""
    lines = [f"Layers: {num_layers}"]

    for i, config in enumerate(configs):
        lines.append(f"\n--- Layer {i + 1} ---")
        lines.append(f"Seed: {config['seed']}")

        noise_name = config["noise_type"].name.replace("NoiseType_", "")
        lines.append(f"Type: {noise_name}")

        fractal_name = config["fractal_type"].name.replace("FractalType_", "")
        lines.append(f"Fractal: {fractal_name}")

        lines.append(f"Freq: {config['frequency']:.4f}")
        lines.append(f"Octaves: {config['fractal_octaves']}")
        lines.append(f"Lacunarity: {config['fractal_lacunarity']:.2f}")
        lines.append(f"Gain: {config['fractal_gain']:.2f}")

        if "cellular_distance_function" in config:
            dist_func = config["cellular_distance_function"].name.replace(
                "CellularDistanceFunction_", ""
            )
            return_type = config["cellular_return_type"].name.replace(
                "CellularReturnType_", ""
            )
            lines.append(f"Cell Dist: {dist_func}")
            lines.append(f"Cell Return: {return_type}")
            lines.append(f"Jitter: {config['cellular_jitter']:.2f}")

    return "\n".join(lines)


def main_loop(width=512, height=512, interval=2.0, save_textures=False, seed=None):
    """
    Main loop that generates and displays random textures.

    Parameters:
    -----------
    width, height : int
        Texture dimensions
    interval : float
        Seconds between texture updates
    save_textures : bool
        Whether to save textures to disk
    seed : int, optional
        Random seed for deterministic generation. If None, uses a random seed.
    """

    # Create RNG with specified or random seed
    if seed is None:
        seed = np.random.randint(0, 2**32 - 1)
    rng = np.random.default_rng(seed)

    print(f"Using random seed: {seed}")
    print("(Use this seed to reproduce the same sequence)")

    plt.ion()  # Enable interactive mode
    fig, (ax_img, ax_text) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]}
    )

    img_display = ax_img.imshow(
        np.zeros((height, width)), cmap="gray", vmin=0, vmax=1
    )
    ax_img.axis("off")
    ax_img.set_title(
        "Random Procedural Texture", fontsize=16, fontweight="bold"
    )

    ax_text.axis("off")
    text_display = ax_text.text(
        0.05,
        0.95,
        "",
        fontsize=9,
        verticalalignment="top",
        family="monospace",
        transform=ax_text.transAxes,
    )

    plt.tight_layout()

    iteration = 0

    print("Generating random textures... Press Ctrl+C to stop.")
    print(f"Texture size: {width}x{height}")
    print(f"Update interval: {interval}s")
    print("-" * 50)

    try:
        while True:
            iteration += 1

            # Generate random texture with deterministic RNG
            texture, configs, num_layers = generate_random_texture(
                rng, width, height
            )

            # Update display
            img_display.set_data(texture)
            config_str = format_config_string(configs, num_layers)
            text_display.set_text(f"Iteration: {iteration}\n\n{config_str}")
            ax_img.set_title(
                f"Random Procedural Texture #{iteration}",
                fontsize=16,
                fontweight="bold",
            )

            fig.canvas.draw()
            fig.canvas.flush_events()

            # Save if requested
            if save_textures:
                filename = f"texture_{iteration:05d}.png"
                plt.imsave(filename, texture, cmap="gray", vmin=0, vmax=1)
                print(f"Saved: {filename}")

            # Print info to console
            print(f"\nIteration {iteration}: {num_layers} layer(s)")
            for i, config in enumerate(configs):
                noise_name = config["noise_type"].name.replace("NoiseType_", "")
                fractal_name = config["fractal_type"].name.replace(
                    "FractalType_", ""
                )
                print(
                    f"  Layer {i + 1}: {noise_name} + {fractal_name} "
                    f"(freq={config['frequency']:.4f}, octaves={config['fractal_octaves']})"
                )

            # Wait before next iteration
            time.sleep(interval)

    except KeyboardInterrupt:
        print(f"\n\nStopped after {iteration} iterations.")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    # Configuration
    TEXTURE_SIZE = 512
    UPDATE_INTERVAL = 0.1  # seconds
    SAVE_TEXTURES = False  # Set to True to save all generated textures
    RANDOM_SEED = None  # Set to an integer for reproducible results, or None for random

    main_loop(
        width=TEXTURE_SIZE,
        height=TEXTURE_SIZE,
        interval=UPDATE_INTERVAL,
        save_textures=SAVE_TEXTURES,
        seed=RANDOM_SEED,
    )
