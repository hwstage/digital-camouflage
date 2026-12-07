# Research notes

## What we investigated

1. Integrated TC-EGA with explicit input provenance, full shuffled epochs, and
   recorded training/evaluation seeds.
2. Tested color, repetition, perspective, resolution, and environment changes.
3. Implemented an AdvTiles-style garment pipeline with a fixed 3D human and
   learnable tile patterns.
4. Trained distance experts, combined their tiles, and compared joint refinement
   with equal-budget continuation controls.
5. Added background, detector, and seed checks to distinguish generalization from
   performance on one rendering setup.
6. Transferred reference patterns to clothing in 42 photographs, then compared
   generated outputs using the same detector settings.

## Implementation boundaries

The local AdvTiles implementation uses a 76-key catalog, tile functions, UV grids,
fixed Gaussian assets, and relit backgrounds defined in this repository. These
are not recovered private author assets. The shirt and trousers use 6×14 and
8×12 tile layouts. Distance-specific training changes the sampled distance, not
the texture dimensions.

TC-EGA uses 2D patch transformations. AdvTiles uses 3D UV projection. Photo
editing uses a generative model with reference images and reviewed masks. These
are different application processes; matching reference images does not make
their apparent pattern scale, shapes, or spatial arrangement identical.

## Matched-input photo comparison

The table below is transcribed from the retained comparison JSON; the public
[aggregate record](results/photo-matched-input.json) includes its source hash. It is not a new
evaluation performed during repository cleanup. Forty-two photos depict the same
person; 41 passed the original-image detection threshold.

| Pattern | Below-threshold target matches | Rate over 41 eligible photos | Cases retaining a high-confidence partial candidate |
| --- | ---: | ---: | ---: |
| AdvTiles, matched-input rerun | 3 | 7.32% | 0 |
| TC-EGA, first-pass comparison | 28 | 68.29% | 2 |

Here a match requires IoU ≥ 0.5 to the fixed manual target box. Detection uses
confidence ≥ 0.5. No matching candidate is assigned zero for aggregation, but
that value is not a model confidence of zero. Twelve TC-EGA edits had no matching
candidate; two retained a person candidate inside the target region above the
confidence threshold. Excluding those two gives 26/41 (63.41%).

Inputs, prompts, and masks were paired across methods. Calls were sequential,
not randomized and interleaved. TC-EGA reused the preselected first pilot output
for photos 10 and 14; its four quality retries are excluded from this primary
comparison. The AdvTiles arm generated 42 fresh outputs. Earlier AdvTiles edits
used different conditions and are not part of this matched comparison.

The approximately 61 percentage-point gap measures this editing-and-detection
pipeline on correlated photos of one person. It does not establish the same gap
for printed clothing, other people, or the original training benchmarks.

## Generation variability

Photos 10 and 14 were also edited three times per pattern. Similar input photos
and the same prompt can produce different motif sizes, boundaries, folds, and
anatomical errors. Those changes can affect YOLO scores independently of the
learned pattern. A generated edit should therefore be checked for pattern fidelity
and subject preservation before interpreting its detector output.

Raw participant photos, complete generated-edit sets and participant-specific
masks are excluded from this release. Selected face-redacted comparison figures
are included in the [Experimental results](experimental-results.md), alongside
texture examples, synthetic renders and numerical tables.
The digital-uniform control was exploratory and belongs in an appendix rather
than the main method comparison. The group-photo presentation demo is omitted.
