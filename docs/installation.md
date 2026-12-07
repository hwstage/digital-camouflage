# Installation

Run commands from the repository root. The code is designed for an editable
installation; paths for data, weights, and outputs are relative to that root.

## Environments

The recorded environments used Python 3.13, PyTorch 2.9.1+cu128, and torchvision
0.24.1+cu128. TC-EGA was run on Windows with an RTX 5060 8 GB. The AdvTiles GPU
pipeline was run on Linux with an RTX PRO 6000 Blackwell 96 GB. Native Windows
CUDA-extension builds for AdvTiles were not validated.

Install `uv` with your preferred package manager, then choose a profile:

```bash
# Linux / WSL2: TC-EGA and the lightweight baseline
bash scripts/setup.sh base 3.13
source .venv/bin/activate

# Linux / WSL2: AdvTiles, rendering, and background relighting
bash scripts/setup.sh advtiles 3.13
```

```powershell
# Windows PowerShell: TC-EGA
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python 3.13
.\.venv\Scripts\Activate.ps1
```

If activation is blocked, invoke `.\.venv\Scripts\python.exe` directly. The setup
scripts create a local environment and install a platform lock. They do not
download datasets or start training.

For CPU development without the CUDA locks:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python -m pytest -q -m 'not gpu'
```

Use `python -m camouflage --device cpu doctor` for a CPU diagnostic, or
`python -m camouflage doctor` for the configured CUDA device.

## TC-EGA data and weights

```bash
python scripts/install_data.py inria
python scripts/install_data.py tcega
```

INRIA contains 614 training and 288 test positive images. The TC-EGA installer
also fetches the upstream training labels, generator, latent code, and YOLOv2
weights. The included vendor code does not contain these assets.

If the INRIA FTP server is unavailable, provide the same archive locally:

```bash
python scripts/install_data.py inria --archive /path/to/INRIAPerson.tar
```

The expected SHA-256 is
`b99619542bb686958364b4acdc9b3c9ace8ad49fa5ed21ab8830a367a37debf7`.
The installer rejects changed files rather than silently accepting them.

For the forest/urban extension, install Mobima before OPEDD:

```bash
python scripts/install_data.py mobima
python scripts/install_data.py opedd
```

## AdvTiles assets and renderer

Use Linux or WSL2 with the `advtiles` environment. Install INRIA first.

```bash
python scripts/install_data.py advtiles
python scripts/prepare_advtiles_cuda.py
export CUDA_HOME="$PWD/.cache/advtiles-build/cuda-12.8"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=4
python scripts/smoke_gsplat.py
python scripts/smoke_advtiles.py --output outputs/renderer_smoke
```

This prepares pinned YOLOv5 v7 sources and weights, public AdvCaT UV assets, HDR
inputs, and 110,000 fixed Gaussians. The CUDA helper installs local build
components, not the NVIDIA driver or a C++ compiler. Linux needs a working C++
toolchain; OpenCV may also need `libgl1` and `libglib2.0-0`.

## Background relighting

```bash
mkdir -p data/processed/advtiles-backgrounds-v2
cp configs/advtiles-background-revisions.json data/processed/advtiles-backgrounds-v2/revisions.json
python scripts/prepare_advtiles_backgrounds.py --output data/processed/advtiles-backgrounds-v2
```

The source split is 608/128/304 INRIA negative images. Four lighting conditions
produce 2,432/512/1,216 train/validation/test images. Variants of one source remain
in the same split. This is a local background protocol, not the paper's exact
dataset.

For a small check, use `--limit-per-split 1` and a different output directory.
Do not train the full experiment on that partial manifest. Relighting requires
additional models and GPU memory; the 8 GB TC-EGA run does not establish that this
stage fits on an 8 GB device.

## Common failures

| Failure | Check |
| --- | --- |
| CUDA unavailable | Driver, selected environment, and WSL GPU access |
| Missing upstream labels | Run the TC-EGA installer; vendor code alone is insufficient |
| Missing Mobima manifest | Install Mobima before OPEDD |
| gsplat compilation fails | `CUDA_HOME`, C++ compiler, and build logs |
| Hash mismatch | Recheck source and download integrity; do not disable verification |
| Resume rejected | Use the original code, input hashes, and configuration |

Formatting changes can change recorded source hashes. This release leaves the
original workspace intact; resume historical runs with their original code
snapshot rather than bypassing their hash checks.
