# Synth generator

Generate paired spectral renderings and dense optical flow from USGS Spectral Library v7 reflectance spectra. The generator is a controlled correspondence benchmark, not a tissue simulator.

## Setup

From the repository root, enter `synth/` and run `uv sync --locked`. Download and extract [USGS Spectral Library v7](https://www.sciencebase.gov/catalog/item/5807a2a2e4b0841e59e3a18d) and point `--raw-folder` to its `ASCIIdata` directory. The first run builds `./usgs.db` in the working directory. Subsequent runs reuse it.

## Generate a small example

```bash
uv run python genflow.py --raw-folder /path/to/ASCIIdata --out-dir ./example --bands Visible,NIR --flows zero --colors grayscale --samples-per-combination 1 --global-seed 0
```

The output directory must be empty or absent. Each run writes PNG pairs, Middlebury flow files, text indexes and a `manifest.json` with arguments, seeds, realized wavelength ranges and file paths. An incomplete run raises an error and records its status in the manifest.

## Options

| Option | Meaning |
|---|---|
| `--flows` | Comma-separated `unrestrained,perspective,zero` |
| `--colors` | `grayscale,rgb`; grayscale uses three equal channels |
| `--pairs paper` | Nine directed spectral pairs from Section 4.2 |
| `--bands` | Band list for all ordered pairs, or `all` |
| `--allow-same-band` | Include same-band pairs with `--pairs all` |
| `--polygons N` | Require N foreground polygons in addition to the background |
| `--samples-per-combination` | Target per flow, directed pair and color mode |
| `--global-seed` | Base seed; failed attempts also advance the seed |

For a configuration matching the paper's listed regimes and directed pairs, use the following command. The choice of six foreground polygons and grayscale is explicit. Exact reproduction of the published files still depends on the original generation settings, material database and software revision.

```bash
uv run python genflow.py --raw-folder /path/to/ASCIIdata --out-dir ./paper_candidate --pairs paper --flows unrestrained,perspective,zero --colors grayscale --polygons 6 --samples-per-combination 100 --global-seed 0
```

The existing real-spectra export contains 2,160 samples across two motion types, 18 directed pairs and two color modes. The separate zero, perspective and unrestrained exports each contain 100 samples. Their filenames alone do not establish the original generation parameters.

## Flow convention

Flow is defined on `img_from` and points to `img_to` in pixel units, with components `[u,v]`. Invalid or occluded pixels are stored as `2e9`. Use `utils.read_flow_flo` and exclude pixels where its validity mask is zero. The layer visibility rule uses an alpha threshold of 0.5.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

The tests use synthetic material fixtures and do not require USGS downloads. The renderer uses sampled reflectance means over each channel interval; changing the integration rule changes the benchmark.

## License

See the [repository license](../LICENSE). The copied flow visualization code retains its MIT notice. USGS source data retain their applicable terms.