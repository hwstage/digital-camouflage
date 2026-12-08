<img width="100%" alt="Digital Camouflage_ 익명화된 탐지 평가" src="https://github.com/user-attachments/assets/3fd2335c-aa1b-402c-8fb0-e9513bcefe0c" />


Research code for learning clothing patterns that reduce person detection.
We started with TC-EGA texture optimization, then implemented an AdvTiles-style
pipeline to study distance-specific patterns, tile selection, and joint refinement.
A separate photo-editing study tested how these patterns behave when transferred
to clothing in real photographs.

**Read the [Experimental results](docs/experimental-results.md)** for the main
findings, example textures, synthetic renders and face-redacted photo comparisons.
The [Project overview](docs/project-overview.md) explains the method sequence,
evaluation rules and implementation boundaries.

The detector weights stay unchanged during pattern training. The trainable
variables are the texture generator, latent code, tile parameters, or tile
selectors, depending on the experiment.

This is a research implementation, not an official AdvTiles release. Some details
were unavailable in the paper or public code and were implemented locally. The
photo edits are generated images, not tests of manufactured clothing.

## What is here

| Part | Implementation |
| --- | --- |
| TC-EGA | Pinned upstream numerical components, full-epoch training, and texture sensitivity experiments |
| AdvTiles | Learnable tile bank, garment UV layouts, a fixed 3D Gaussian human, and YOLOv5 evaluation |
| Distance experiments | Near, middle, and far experts; per-cell expert selection; joint selector/shape refinement |
| Evaluation | Paired rendering conditions, clean-conditioned attack success, held-out backgrounds and detectors, seed summaries |
| Photo processing | Reviewed-mask preparation, local compositing, YOLO boxes and scores, and partial-detection diagnostics |

```mermaid
flowchart LR
    A[Data and labels] --> B[Pattern training]
    B --> C[2D patch or 3D garment rendering]
    C --> D[Detection evaluation]
    B --> E[Reference textures]
    F[Photos and reviewed garment masks] --> G[External image editing]
    E --> G
    G --> H[Restore pixels outside the mask]
    H --> I[Paired photo evaluation]
```

## Start here

Use Python 3.13 for the recorded environments. The package accepts Python
3.11–3.13, but the CUDA lock files were recorded on 3.13.

```bash
# Linux / WSL2; requires uv and an NVIDIA driver
bash scripts/setup.sh base 3.13
source .venv/bin/activate
python -m camouflage doctor
python -m pytest -q -m 'not gpu'
```

For AdvTiles, use `bash scripts/setup.sh advtiles 3.13` instead. Windows setup,
CPU-only development, CUDA build requirements, and data downloads are documented
in [Installation](docs/installation.md).

Prepare TC-EGA inputs and run a short training check:

```bash
python scripts/install_data.py inria
python scripts/install_data.py tcega
python -m camouflage.tcega_epochs --protocol upstream --stage both \
  --epochs 1 --batch-size 8 --seed 42 --patience 0
```

This performs real parameter updates. It is a smoke run, not a reproduction of
the full experiment. See [Experiments](docs/experiments.md) for the full schedules
and the differences between `upstream`, `official`, and `development` protocols.

## Repository layout

```text
src/camouflage/       training, rendering, metrics, and photo utilities
src/camouflage/_vendor/tcega/
                     pinned numerical code and its original license
scripts/             setup, data preparation, and recorded experiment runners
configs/             input revisions, split rules, and experiment plans
tests/               numerical, protocol, checkpoint, and data-integrity tests
docs/                methods, installation, experiment recipes, and limitations
examples/            a provider-neutral clothing-edit prompt
```

The module names used by recorded runs are retained. [Code map](docs/code-map.md)
separates reusable entry points from historical orchestration scripts. Dataset
files, checkpoints, private photos, API responses, caches, and presentation
materials are not included.

## Reading the results

For synthetic evaluations, attack success is measured only on observations where
the clean reference person was detected. A missing full-body match does not
necessarily mean that no part of the person was detected. The photo utilities
report both target-box matching and candidates centered inside that target.

[Research notes](docs/research-notes.md) records the experiment sequence and the
matched-input photo comparison. [Photo workflow](docs/photo-workflow.md) explains
mask review, generation variability, and what the public tools can reproduce.

## Development

```bash
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m pytest -q -m 'not gpu'
python scripts/check_release.py
```

These checks do not download datasets or run full GPU training. See
[Validation](docs/validation.md) for checks performed on this release.

## Attribution and licensing

TC-EGA components are adapted from
[WhoTHU/Adversarial_Texture](https://github.com/WhoTHU/Adversarial_Texture).
Upstream licenses and provenance are retained. Data, model weights, and 3D assets
are downloaded separately under their publishers' terms.

No project-wide license has been selected for the team's original code. Public
availability alone does not grant an open-source license. See
[Third-party notices](THIRD_PARTY_NOTICES.md) and [release notes](DISTRIBUTION.md).
