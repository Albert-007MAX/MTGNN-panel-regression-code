# MTGNN Code Release

This repository provides the MTGNN model architecture and a general training
workflow for panel-style multivariate time-series regression. It is intended to
support code review and methodological reproducibility.

The repository deliberately contains **no empirical data, spatial vector data,
node identifiers, coordinates, trained checkpoints, intermediate arrays, or
study results**. Users must prepare and retain all application data locally.

## Contents

- `src/mtgnn/model.py`: MTGNN architecture.
- `src/mtgnn/layers.py`: temporal convolution, graph construction, graph
  propagation, and normalization layers.
- `src/mtgnn/data.py`: local NumPy dataset loading utilities.
- `src/mtgnn/engine.py`: training and evaluation routines.
- `train.py`: command-line training entry point.
- `configs/panel_example.json`: editable example hyperparameter configuration.
- `scripts/smoke_test.py`: architecture-only forward-pass check.
- `scripts/training_smoke_test.py`: end-to-end synthetic-data check.

## Model

The implementation follows the MTGNN design: an adaptive directed graph is
constructed from two learnable node embeddings and sparsified with a Top-k
operation. Gated multi-scale dilated temporal convolutions are combined with
bidirectional graph propagation, residual paths, skip connections, and layer
normalization. The graph is learned as part of the prediction task.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Private data format

Provide a local directory containing `train.npz`, `val.npz`, and `test.npz`.
Each file must contain arrays named `x` and `y`.

```text
x: [samples, input_steps, nodes, input_features]
y: [samples, 1, nodes, 1]
```

`y` may alternatively be stored as `[samples, nodes]`; the loader converts it
to the required four-dimensional form. Splits should be created in chronological
order before training. The number and order of nodes must be consistent across
the three files.

If the target has been standardized, optionally provide `target_scaler.npz` in
the same directory, with `y_mean` and `y_std` arrays. This scaler is used only
to convert validation and test metrics back to the original target scale.

## Training

```bash
python train.py \
  --config configs/panel_example.json \
  --data-dir /path/to/private_data \
  --output-dir outputs/run_001
```

The script infers the input sequence length, node count, and feature count from
the private arrays. It saves the best validation checkpoint, the resolved
configuration, and validation/test metrics only to the local output directory.
Those outputs are excluded by `.gitignore`.

The default configuration learns an adaptive graph. To use a fixed graph, set
`build_adaptive_adj` to `false` in the configuration and provide a square local
`.npy` adjacency matrix through `--adjacency`.

For a fixed random seed, the script configures Python, NumPy, and PyTorch for
reproducible execution where supported by the installed PyTorch version and
hardware.

## Verification

```bash
python scripts/smoke_test.py
python scripts/training_smoke_test.py
```

Both checks generate only temporary synthetic arrays and do not require or
expose application data.

## Attribution and license

The architecture and core layers are adapted from the original MTGNN
implementation by Zonghan Wu and collaborators. Please cite the original work:

> Wu, Z., Pan, S., Long, G., Jiang, J., Zhang, C., and Zhang, S. (2020).
> Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural
> Networks. Proceedings of KDD 2020.

The upstream MIT license is retained in `LICENSE`. See `NOTICE.md` for details.
