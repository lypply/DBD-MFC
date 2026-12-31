# DBD-MFC

**Multivariate Probabilistic Time Series Forecasting via Dual-Branch Diffusion with Multi-Frequency Conditioning**

DBD-MFC is a decoupled diffusion framework for multivariate probabilistic time series forecasting. It first produces deterministic baseline forecasts and multi-frequency conditional representations, then models residual uncertainty through a dual-branch denoising network.

## Overview

- **Multi-Frequency Point Conditioning (`model/condition_models/point.py`)**: Combines a patch-based forecasting backbone (`point_backbone`) with learnable soft frequency-domain decomposition (`SoftFreqDomainDecomp`) and dynamic frequency-band gating (`DynamicFreqGating`) to generate deterministic mean predictions and multi-frequency conditioning features.
- **Dual-Branch Denoising Network (`model/denoise_models/PatchDN.py`)**: Uses `PatchDN` to jointly capture structural and stochastic residual dynamics via two branches—`StructuredBlock` (trend–season decomposition, frequency-band gating, channel MLP, and patch MLP) and `PatchDNBlock` (diffusion-timestep- and condition-modulated patch attention)—with dynamic patching support.
- **Decoupled Diffusion & Fast Sampling (`model/diffusion_models/`, `model/samplers/`)**: Models forecast residuals conditioned on historical context and multi-frequency cues, and generates probabilistic trajectories via `DPM-Solver` sampling.

## Repository Structure

```text
DBD-MFC/
├── runner.py          # Main entry point for training and evaluation
├── data_provider/
│   ├── data_factory.py                # Dataset and DataLoader factory
│   └── data_loader.py                 # ETT and multivariate forecasting loaders
├── layers/
│   ├── point/                         # Point backbone, blocks, and layers
│   └── ...                            # Embedding, RevIN, decomposition, and sparse linear layers
├── model/
│   ├── configs/toy_8gauss.yml         # Base diffusion configuration
│   ├── condition_models/
│   │   └── point.py                   # Multi-frequency point conditioning model
│   ├── denoise_models/
│   │   ├── PatchDN.py                 # Dual-branch PatchDN denoiser
│   │   └── dm_layers/                 # Embedders and positional encoding layers
│   ├── diffusion_models/              # Decoupled diffusion wrapper (diffuMTS)
│   ├── exp/                           # Training and evaluation loops (exp_basic, exp_main)
│   └── samplers/                      # DPM-Solver sampler
├── scripts/
│   └── run_ettm1.sh                   # ETTm1 training and evaluation script (96 -> 192)
├── utils/                             # Metrics, time features, and helper utilities
├── requirements.txt
└── .gitignore
```

## Installation

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
conda create -n dbdmfc python=3.10 -y
conda activate dbdmfc

# Install PyTorch matching your CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

## Data Preparation

Download `ETTm1.csv` from the official ETT repository ([ETDataset](https://github.com/zhouhaoyi/ETDataset)) and place it at:

```text
dataset/
└── ETT-small/
    └── ETTm1.csv
```

## Usage (ETTm1 Example)

Run training and evaluation (`seq_len=96`, `pred_len=192`):

```bash
bash scripts/run_ettm1.sh
```

Override defaults with environment variables as needed:

```bash
ROOT_PATH=./dataset/ETT-small/ \
DATA_PATH=ETTm1.csv \
GPU=0 \
SEQ_LEN=96 \
PRED_LEN=192 \
DPM_STEPS=20 \
bash scripts/run_ettm1.sh
```

- Checkpoints are saved under `./checkpoints/`.
- Evaluation metrics (`MSE`, `MAE`, `CRPS`, `CRPS_sum`, `PICP`, `MPIW`, parameter counts, and inference costs) are saved under `./test_results/`.

## Citation

If you find **DBD-MFC** useful in your research, please consider citing:

```bibtex
@article{dbdmfc2026,
  title  = {Multivariate Probabilistic Time Series Forecasting via Dual-Branch Diffusion with Multi-Frequency Conditioning},
  author = {Li, Yaping and Guo, Qiang and Zhang, Yongxia},
  year   = {2026}
}
```
