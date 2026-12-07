# Experiment recipes

Use fresh output directories. The commands below perform training or evaluation;
installation alone does neither. Replace uppercase placeholders with actual run
paths. They are not literal directory names.

## TC-EGA

The full upstream-label schedule trains the generator and then the latent code:

```bash
python -m camouflage.tcega_epochs --protocol upstream --stage both \
  --epochs 2000 --batch-size 8 --seed 42 --patience 0 --save-every 100
python -m camouflage.tcega evaluate --split test --protocol official --batch-size 8 --seed 42
python -m camouflage.tcega_final --training-run outputs/UPSTREAM_RUN --output outputs/final_comparison
```

The protocol names predate this release:

| Name | Meaning |
| --- | --- |
| `upstream` | Full training split with the upstream-provided labels |
| `official` | Integration using regenerated pseudo-labels; not the same label protocol |
| `development` | Internal validation split and development stopping rules |

For `tcega_epochs`, `--epochs` is the number of **additional epochs per selected
stage**. Resuming a stage checkpoint resumes that stage, not the entire two-stage
sequence. Test images are not used to train or select checkpoints.

Color, repetition, perspective, and resolution experiments have separate modules:

```bash
python -m camouflage.tcega_color --training-run outputs/UPSTREAM_RUN --baseline-run outputs/final_comparison --output outputs/color
python -m camouflage.tcega_repeat --training-run outputs/UPSTREAM_RUN --baseline-run outputs/final_comparison --output outputs/repeat
python -m camouflage.tcega_repeat_recovery --training-run outputs/UPSTREAM_RUN --output outputs/recovery --epochs 200
python -m camouflage.tcega_repeat_joint --training-run outputs/UPSTREAM_RUN --recovery-run outputs/recovery --output outputs/joint --epochs 200
python -m camouflage.tcega_repeat_extend --joint-run outputs/joint --output outputs/extended --max-epoch 2000 --patience 100
```

For the environment experiment:

```bash
python -m camouflage.environment_experiment --condition forest --seed 42 --epochs 500 --output outputs/forest_s42
```

Repeat with `urban` and `mixed`, and seeds 43 and 44. This experiment keeps the
official generator fixed and trains the latent code. The forest split is not a
location- and subject-independent benchmark.

## AdvTiles baseline and distance experts

```bash
python -m camouflage.advtiles_train --output outputs/all_s42 \
  --background-manifest data/processed/advtiles-backgrounds-v2/manifest.json \
  --epochs 800 --batch-size 32 --patience 801 --seed 42

python -m camouflage.advtiles_distance_train --output outputs/near_s42 \
  --background-manifest data/processed/advtiles-backgrounds-v2/manifest.json \
  --distance-min 3 --distance-max 5 --epochs 800 --batch-size 32 --patience 801 --seed 42
```

Middle and far experts use 5–7 m and 7–9 m. Only the training distance interval
changes; garment layout and texture size stay fixed. The 801 patience value keeps
the 800-epoch schedule from stopping early. AdvTiles `--epochs` is a **total epoch
limit**, unlike the TC-EGA epoch argument.

Evaluation uses 1,216 test backgrounds at five distances: 3, 4.5, 6, 7.5, and 9 m.
Those 6,080 observations are correlated by source background and lighting variant.

## Expert selection and joint refinement

Create a JSON file mapping `baseline`, `near`, `middle`, and `far` to four distinct
run directories trained with the same seed. Pass it to the parent-routing wrapper:

```bash
python scripts/run_advtiles_parent_seed.py --stage composition --parents parents.json \
  --seed 42 --output outputs/composition_s42 --epochs 200
python scripts/run_advtiles_parent_seed.py --stage joint --parents parents.json \
  --seed 42 --output outputs/joint_s42 --crossover outputs/composition_s42 --epochs 200
python scripts/run_advtiles_parent_seed.py --stage control --parents parents.json \
  --seed 42 --mode selection_continue --output outputs/selection_s42 \
  --crossover outputs/composition_s42 --joint-reference outputs/joint_s42 --epochs 200
```

Selection learns which distance expert supplies each garment cell. Joint
refinement also updates the expert tile shapes. The selection-only control uses
the same initialization and additional training budget. It is needed to separate
the effect of shape updates from the effect of simply training longer.

The `checked_*` runners retain stricter initialization checks introduced after
CPU/CUDA boundary differences were observed. The routing wrapper selects the
recorded variant for seed 44. These versions are kept separate to preserve the
meaning of earlier runs.

## Historical orchestration

The distance and verification queues retain dated run names and dependencies.
They are included because their protocol invariants are tested, not as an
automatic quickstart. Frozen queue-state JSON files containing old process IDs
are excluded. Build a plan for the current machine before using a queue. Fresh experiments should
start with the explicit commands above.

The early Penn-Fudan/YOLO11 baseline remains available through `python -m
camouflage`, but is not the main research path described here.
