<img width="100%" alt="Digital Camouflage: adversarial clothing patterns for person detection. AdvTiles shirt and trouser textures, TC-EGA textures, and an escalator photo before and after a pattern edit with person boxes" src="https://github.com/user-attachments/assets/3fd2335c-aa1b-402c-8fb0-e9513bcefe0c" />

BOAZ Mini Project 2 · *월리를 못 찾아라!* · 송현우, 이수빈, 전혜린, 한정재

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

## Key results

| Experiment | Setup | Result |
| --- | --- | --- |
| TC-EGA reproduction | YOLOv2 · INRIA Test, 288 images · AP50 (lower = stronger attack) | No pattern 91.11% → our retrained pattern 36.55% (upstream weights 36.58%) |
| AdvTiles joint refinement | YOLOv5s · 3D synthetic, 6,080 views · ASR (higher = stronger attack) · 3 training seeds | 94.92 ± 0.86% vs 94.34 ± 0.74% for the full-range baseline (+0.58 pp, same direction in every seed) |
| Transfer to other detectors | AdvTiles patterns fixed, no retraining | Faster R-CNN 38.48%, YOLOv5m 58.83% ASR |
| Real photos, matched inputs | 41 photos of one person · generative clothing edit · YOLOv5s, confidence ≥ 0.5 | Target missed: TC-EGA 28/41 (68.3%), AdvTiles 3/41 (7.3%) |

Rows use different detectors, application methods and denominators, so they are
not a ranking. Full tables and figures are in
[Experimental results](docs/experimental-results.md).

## Real-photo test

We took 42 photos of one person in four places, segmented the clothing, and had an
image editor redraw it with each learned pattern. Pixels outside the clothing mask
were restored to the original before running YOLOv5s.

![Photo 10: original with a person box, clothing segmentation, reviewed mask, and edits with AdvTiles and TC-EGA patterns](docs/assets/experiment-results/photo-pipeline-10.png)

| Scene | Eligible photos | Target missed: AdvTiles | Target missed: TC-EGA |
| --- | ---: | ---: | ---: |
| Escalator, lower body hidden | 8 | 0 | 2 |
| Garden, near | 5 | 0 | 5 |
| Garden, far | 5 | 0 | 5 |
| Shop alley | 2 | 0 | 2 |
| Street, far | 14 | 1 | 7 |
| Street, near | 7 | 2 | 7 |
| **Total** | **41** | **3 (7.3%)** | **28 (68.3%)** |

Both patterns used the same photos, prompt and masks, with one generation per
photo. Photo 08 was already missed before editing and is excluded. For TC-EGA,
"missed" means no full-body match; in 2 of the 28 cases a partial person box
(head or upper body) still scored ≥ 0.5.

The editor redraws the pattern every time. Three generations of the same photo
gave different motifs and scores:

![Photo 10: original and three generations each for AdvTiles and TC-EGA, with person boxes](docs/assets/experiment-results/photo-repeat-10.png)

Details: [Photo workflow](docs/photo-workflow.md) ·
[Experimental results §5](docs/experimental-results.md#5-real-photo-edits-useful-diagnostics-limited-causal-attribution)

## Limitations and next steps

- The image editor reinterprets the reference pattern, so motif size and placement
  change between generations and do not match the trained texture exactly.
- A missed full-body match can still leave head or upper-body detections.
- The photo study covers one person, 42 photos and one detector. No printed
  clothing was tested.

Next steps: apply the patterns without a generative editor, print and wear them,
and test new people and places.

## What is here

| Part | Implementation |
| --- | --- |
| TC-EGA | Pinned upstream numerical components, full-epoch training, and texture sensitivity experiments |
| AdvTiles | Learnable tile bank, garment UV layouts, a fixed 3D Gaussian human, and YOLOv5 evaluation |
| Distance experiments | Near, middle, and far experts; per-cell expert selection; joint selector/shape refinement |
| Evaluation | Paired rendering conditions, clean-conditioned attack success, held-out backgrounds and detectors, seed summaries |
| Photo processing | Reviewed-mask preparation, local compositing, YOLO boxes and scores, and partial-detection diagnostics |

The presentation, docs and code use different names for the same AdvTiles steps:

| Presentation (Korean) | Docs | Code |
| --- | --- | --- |
| 거리별 특화 학습 | near, middle and far experts | `advtiles_distance_train.py` |
| 타일 조합 (formerly 교배) | expert selection | `advtiles_crossbreed.py`, `advtiles_crossbreed_train.py` |
| 공동 학습 | joint selection and shape refinement | `advtiles_crossbreed_joint*.py` |
| 강화된 기준 모델 | full-range continuation | `advtiles_control*.py`, `advtiles_seed_control*.py` |

![Digital Camouflage pipeline: TC-EGA and AdvTiles patterns are trained, applied as 2D patches or 3D garment textures and evaluated with YOLOv2 and YOLOv5s; in a separate photo study, reference textures and garment masks go to an image editor, pixels outside the mask are restored, and the photo is evaluated](docs/assets/experiment-results/pipeline-overview.png)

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
