# XSpecCorr checkpoints

These are the five cross-spectral Sintel-stage checkpoints supplied with this checkout. Strict state-dictionary loading and CPU inference were verified for each file. The interfaces accept RGB tensors or a single channel replicated to three channels. The checkpoint first convolutions retain three-channel inputs (SEA-RAFT context receives the concatenated pair).

| Model | File | Bytes | SHA-256 |
|---|---|---:|---|
| raft | `raft-sintel_xspec_v1.pth` | 21108040 | `ac278cfa215eb7ef3bbbb4916b9d8babe5e0d80c2058668baa6f1ee5ec140fbd` |
| dip | `dip-sintel_xspec_v1.pth` | 21526199 | `737f5901c8c712ba10ea466dd1b7036660d5cffef7786cf2b0d76ae52f513283` |
| gma | `gma-sintel_xspec_v1.pth` | 23804421 | `843f575a38fab065ed9ad408372d56f5b907dbc06720ab46f754f01530729f6c` |
| searaft | `searaft-sintel_xspec_v1.pth` | 78904167 | `d870463a483506ed85cdded3ac9efed9a0f329cb7ce362a46439c554847c2423` |
| skflow | `skflow-sintel_xspec_v1.pth` | 25403664 | `12348ba8e4c6d310e60ed55700d482f66221b9033437c782f4712aacc6029483` |

## Provenance and use

Architectures and training augmentation were adapted from the local CVGEvaluationHyperspectralOpticalFlow revision `b39810778cbb6446b4c6f05d23dd23ef0a91f599`. The source training launcher specifies Chairs, Things, then Sintel-stage training and `func_full_permute_two`. Exact checkpoint training logs and selection history have not been independently verified.

The architecture source licenses are preserved in `methods/{RAFT,DIP,GMA,SEA_RAFT,SKFlow}/LICENSE`. The Fraunhofer license applies to the Fraunhofer-provided portions. The Fraunhofer license in the repository root describes the terms for Fraunhofer-provided software and binaries, excluding third-party materials. Architecture licenses are listed separately above.

Use `python -m xspec_corr.infer --help` for inference. Input image values are 0–255 and output is a forward flow in pixel units.
