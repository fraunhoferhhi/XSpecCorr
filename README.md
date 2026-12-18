<div align="center">

# XSpecCorr
### Cross-Spectral Dense Correspondence for Multimodal Spectral Medical Imaging

**Eric L. Wisotzky · Jost Triller · Simon W. Härtl · Oliver T. Bruns · Peter Eisert · Anna Hilsmann**

**2nd Data Curation & Augmentation in Medical Imaging Workshop – ECCV 2026**

🏆 **Best Paper Award** at the Data Curation & Augmentation in Medical Imaging Workshop at ECCV 2026. [Award announcement](https://lnkd.in/p/dxNwvn9N).

[Paper](https://arxiv.org/abs/2608.28341) | [Generator](synth/README.md) | [Models](docs/model-cards.md) | [Citation](#citation)

</div>

XSpecCorr provides a synthetic cross-spectral correspondence generator, five trained checkpoints, and tools for inference and valid-pixel evaluation.

## Repository structure

| Folder | Contents |
|---|---|
| `synth/` | Synthetic dataset generator, configuration, flow visualization, dependencies and tests |
| `models/` | Five trained cross-spectral model checkpoints |
| `methods/` | RAFT, DIP, GMA, SEA-RAFT and SKFlow implementations and their licenses |
| `xspec_corr/` | Model loading, inference, evaluation, augmentation utilities and tests |
| `docs/` | Model information and software license provenance |

The repository root also contains this README, the software license, citation metadata and the model environment configuration.

## Setup

Use Python 3.12 or newer and `uv`. Run the following from the repository root.

```bash
git clone https://github.com/fraunhoferhhi/XSpecCorr.git
cd XSpecCorr
uv sync
```

The root environment contains PyTorch and the model tools.

## Inference

The five checkpoints in `models/` are documented in the [model cards](docs/model-cards.md). Use `raft`, `dip`, `gma`, `searaft` or `skflow`.

```bash
uv run python -m xspec_corr.infer --model raft --from-image from.png --to-image to.png --output flow.flo
```

Images are read as RGB 0–255. Flow is defined on the first image and points to the second in pixel units. Use `--checkpoint PATH` to override the default weights.

## Evaluation

```bash
uv run python -m xspec_corr.evaluate --model raft --root /path/to/synthetic_zero_flow_samples --output results/raft-zero.json
```

The evaluator accepts a directory of triplets or a relative `--index` file. It excludes invalid ground-truth pixels and reports pooled pixel EPE, mean per-image EPE and, when `index_*.txt` files are present, per-group image means. The JSON includes sample-level results. The example requires a local copy of the dataset.

## Generate Synth data

The generator has a separate environment. From the repository root

```bash
cd synth
uv sync --locked
uv run python genflow.py --raw-folder /path/to/usgs_splib07/ASCIIdata --out-dir ./example --bands Visible,NIR --samples-per-combination 1 --global-seed 0
cd ..
```

Download the [USGS Spectral Library v7](https://www.sciencebase.gov/catalog/item/5807a2a2e4b0841e59e3a18d) and use its extracted `ASCIIdata` directory. The generator writes PNG pairs, `.flo` files, indexes and a manifest. It refuses nonempty output directories. See [generator options](synth/README.md) for Zero, Perspective, Extreme and paper band pairs.

Synth separates geometric displacement from wavelength-dependent appearance. It is a controlled correspondence benchmark. The paper describes 768 × 512 images and 100 samples per motion regime and spectral range. Exact original generation settings remain unverified.

## Data availability

Synth downloads are available on [Fraunhofer HHI CVG website](https://cvg.hhi.fraunhofer.de/). The generator can be used independently.


## Published results

The following examples are published EPE values in pixels from Table 4 of the [paper](https://arxiv.org/abs/2608.28341). Lower is better.

| Architecture | Model variant | Synth-Extreme | Synth-Perspective | Synth-Zero |
|---|---|---:|---:|---:|
| RAFT | Original | 53.107 | 40.682 | 16.423 |
| RAFT | Cross-spectral | 7.389 | 6.054 | 0.108 |

See the paper for the complete results and training protocol. The evaluator reports valid-pixel EPE for the supplied data.

## Tests

```bash
uv run python -m unittest xspec_corr.test_metrics -v
cd synth
uv run python -m unittest discover -s tests -v
cd ..
```

Set `XSPEC_TEST_MODELS=1` to run `python -m unittest xspec_corr.test_models -v` against all five local checkpoints.

## License

Fraunhofer-provided software is distributed under the [Fraunhofer academic-use license](LICENSE). Commercial use requires a separate license. Architecture source licenses are preserved under `methods/`. The repository license covers Fraunhofer-provided software and binaries subject to its stated scope. USGS source materials retain their applicable terms.

## Acknowledgements

We thank [Tom Runia](https://github.com/tomrunia/OpticalFlow_Visualization) for the MIT-licensed flow visualization code. Its license is included in [synth/LICENSE-flow-viz.txt](synth/LICENSE-flow-viz.txt). We acknowledge the U.S. Geological Survey for the measured reflectance spectra.

This work was funded by BMFTR, project REFRAME, grant 01IS2407A.

## Citation

```bibtex
@inproceedings{wisotzky2026xspec,
  title     = {Cross-Spectral Dense Correspondence for Multimodal Spectral Medical Imaging},
  author    = {Wisotzky, Eric L. and
               Triller, Jost and
               H{\"a}rtl, Simon W. and
               Bruns, Oliver T. and
               Eisert, Peter and
               Hilsmann, Anna},
  booktitle = {ECCV 2026 Workshop on Data Curation \& Augmentation in Medical Imaging},
  year      = {2026}
}
```

Preprint: [arXiv:2608.28341](https://arxiv.org/abs/2608.28341). Final proceedings metadata will be added when available. GitHub-readable metadata is provided in [CITATION.cff](CITATION.cff).

Please also cite **Kokaly et al., USGS Spectral Library Version 7 (2017)** when using spectral-library-derived data.

## Contact

Eric L. Wisotzky, Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany. For questions, open an issue on GitHub.
