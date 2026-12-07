# Project overview

We built a pipeline for learning clothing patterns and measuring how they affect
person detection. The work began with TC-EGA texture optimization, continued with
an AdvTiles-style garment renderer and distance-specific training, and ended with
a separate study of pattern transfer to real photographs.

The main contribution of this repository is the connected workflow: preparing
data, training patterns, rendering garments, evaluating detection, and tracing
photo edits back to their inputs. This document explains what we implemented and
how the experiments fit together. Commands are in [Experiment recipes](experiments.md).

## The system

```mermaid
flowchart TD
    A[Images, labels, backgrounds and garment assets] --> B[Prepare splits and record input hashes]
    B --> C[TC-EGA texture optimization]
    B --> D[AdvTiles-style tile optimization]
    C --> E[Transform and apply a 2D patch]
    D --> F[Render garment UV textures on a fixed 3D human]
    E --> G[Evaluate clean and patterned inputs under paired conditions]
    F --> G
    C --> H[Export reference patterns]
    D --> H
    I[Real photographs] --> J[Extract clothing regions and review masks]
    J --> K[Generate clothing edits using reference patterns]
    H --> K
    K --> L[Restore original pixels outside clothing]
    L --> M[Evaluate original and edited photographs]
    M --> N[Create face-redacted publication copies]
```

The detector's weights remain unchanged during pattern training. We update the
texture generator, latent code, tile shapes or tile selectors, depending on the
experiment. Gradients can pass through a fixed detector to the pattern; fixing
its weights does not mean removing it from the optimization graph. During
evaluation, neither the pattern nor the detector is updated.

## Data preparation

The training branches use different representations. TC-EGA applies transformed
2D patches to labeled person images. AdvTiles renders a clothed 3D human against
prepared backgrounds. The real-photo study starts from whole photographs and
reviewed clothing masks.

| Input | Preparation | Reason |
| --- | --- | --- |
| Person images and labels | Record dataset revisions and distinguish upstream labels from regenerated pseudo-labels | Changing the labels changes the training protocol |
| Backgrounds | Build split manifests and track source images and lighting variants | Related variants must not be mistaken for independent observations |
| Human and garment assets | Fix the human representation and garment UV layouts | Pattern comparisons should not also change the body or clothing geometry |
| Real photographs | Correct EXIF orientation, retain the full frame, and record the target-person box | Cropped illustrations must not silently become detector inputs |
| Clothing masks | Segment a target crop, then review upper and lower garment boundaries | Hands, faces, railings and other people must stay outside the edit region |

Training, checkpoint selection and final testing are separate steps. In the
development protocol, validation controls checkpoint selection; test images are
not used for training or selection. Runs record seeds, configuration, input
hashes and checkpoint provenance so a later comparison can identify what changed.

## TC-EGA: learning a texture

We integrated pinned upstream TC-EGA numerical components and added full shuffled
training epochs, checkpoint handling and explicit protocol records.

Training has two stages. The first updates the generator-side model. The second
holds that model fixed and optimizes a latent code to obtain a particular
texture. The resulting texture is evaluated through the 2D patch application
process, including the transformations specified by the experiment.

The follow-up experiments changed color, repetition, perspective, resolution and
background environment. These address different questions: a changed appearance
can weaken a previously learned texture, while further optimization can test
whether it recovers under the changed condition. Recovery and joint-training
runs are therefore distinct from evaluations that only transform a fixed texture.

The repository retains three protocol names: `upstream` uses upstream-provided
training labels; `official` is a local integration using regenerated
pseudo-labels; `development` adds internal validation rules. Despite its name,
`official` should not be read as an exact reproduction of the upstream label
protocol.

## AdvTiles: learning and combining garment tiles

Our AdvTiles-style implementation uses a learnable tile bank, garment UV layouts,
a fixed 3D Gaussian human representation and a YOLOv5 detector. The shirt uses a
6 × 14 layout and the trousers an 8 × 12 layout. The local tile catalog and assets
are implementation choices; this is not the authors' official AdvTiles code.

We first trained a pattern across the full distance range. We then trained near,
middle and far experts over 3–5 m, 5–7 m and 7–9 m. Only the sampled distance
interval changes in this comparison. We do not enlarge the texture or change
the garment layout for the far-distance expert.

The next step combines those experts at the garment-cell level:

1. **Selection:** learn which expert supplies each cell while keeping the parent
   tile shapes fixed.
2. **Joint refinement:** update the selectors and expert tile shapes together.
3. **Continuation control:** keep training selection alone from the same starting
   point, with the same additional budget.

The continuation control matters because a better result after joint refinement
could otherwise come from extra optimization time. Parent runs, seeds and
initialization checks are recorded so the comparison does not silently use a
different starting pattern.

## Synthetic evaluation

Clean and patterned renders use paired conditions. The distance evaluation uses
1,216 test backgrounds at 3, 4.5, 6, 7.5 and 9 m, producing 6,080 observations per
evaluated pattern. Repeated backgrounds and lighting variants make these
observations correlated; they are not 6,080 independent scenes.

Attack success is conditioned on the clean reference being detected:

```text
eligible = observations where the clean reference is detected
attack success rate = eligible observations where the patterned target is missed
                      / number of eligible observations
```

This avoids crediting a pattern for a failure that already occurred without it.
We also added held-out background, detector and seed checks. These probe how
dependent a result is on one setting; they do not establish reliability in every
environment. Use the recorded protocol for each experiment rather than assuming
the photo-study thresholds apply to all synthetic evaluations.

## Real photographs: a separate application study

The 42-photo study uses multiple views of one person. SegFormer provided an
initial clothing segmentation, followed by manual review of shoulders, hands,
occlusions and garment labels. The reviewed upper and lower masks define the
allowed editing region.

We supplied photographs, masks and reference patterns to an external image
editor. After generation, local compositing restored the original pixels outside
the clothing mask. This preserves the surrounding scene, but it does not make
the generated pattern an exact copy of a UV texture.

There are three different application processes in this project:

| Branch | How the pattern reaches the image | What determines its appearance |
| --- | --- | --- |
| TC-EGA training/evaluation | 2D patch transformation | Patch size, transform and sampling settings |
| AdvTiles training/evaluation | 3D garment UV rendering | UV layout, camera distance, pose and rendering settings |
| Real-photo study | Generative image editing followed by masked compositing | Reference image, prompt, mask and the generated output |

The photo editor can change motif size, boundaries, repetition and placement.
Similar photographs can consequently yield different detector results. For
photos 10 and 14, we generated three edits per pattern to inspect this variability.
We also retained first-pass failures and recorded quality retries separately.
These are generated-photo experiments, not tests of printed garments worn in
front of a camera.

### Reading the photo results

Original and edited full frames are evaluated with the same YOLOv5 settings:
416 × 416 letterboxing, a confidence threshold of 0.5 and target-match IoU of
0.5. The manual person box identifies the target. Figures may show enlarged
crops for inspection, but those crops are not the inference inputs.

A failed full-body match can coexist with a confident detection of part of the
person. We therefore record both target matches and person candidates centered
inside the target region. A candidate can also belong to an overlapping person,
so this diagnostic requires visual review. If no box meets the matching rule,
the aggregate record uses zero; that is not a predicted confidence of zero.

In the matched-input comparison, 41 of the 42 originals were eligible. AdvTiles
produced 3 below-threshold cases (7.32%); TC-EGA produced 28 (68.29%), including
two cases with a high-confidence partial candidate. Excluding those two gives
26/41 (63.41%). The [retained aggregate record](results/photo-matched-input.json)
and [research notes](research-notes.md) document the counts and comparison rules.

The roughly 61 percentage-point difference describes this editing-and-detection
pipeline on correlated photographs of one person. It is not a direct comparison
of the two methods on their original benchmarks. Calls were sequential, and
pattern fidelity was not guaranteed by identical prompts. The four TC-EGA
quality retries are excluded from this primary comparison.

## Publication and reproduction

Face-redacted copies of the photographs, edits and report figures were prepared
locally after evaluation. The redaction workflow used OpenCV face detection,
reviewed head regions and crop-aware transfer to comparison panels. Original
research files were preserved. Published boxes and confidence values must be
read as results from the unredacted inputs; mosaicing changes an image and can
change detector output.

This GitHub repository contains source code, documentation, aggregate results and
reviewed example figures in the [Experimental results](experimental-results.md).
Selected real-photo comparisons are face-redacted. Raw participant photographs,
full generated-edit sets, masks and separate redacted image archives are not
included. The group-photo presentation demo is outside the
research comparison. The exploratory digital-pattern control belongs in the
appendix, and the discarded fabric-photo control is not part of the comparison.

The public photo utility accepts an already reviewed mask, prepares editor
inputs, composites a supplied output and evaluates the pair. It does not automate
mask review or bundle the historical external API client. See
[Photo workflow](photo-workflow.md) for the interface and its limits.

For the code, begin with [Installation](installation.md), then choose a branch in
[Experiment recipes](experiments.md). [Code map](code-map.md) locates the modules,
and [Validation](validation.md) states which release checks were run. Reproducing
a historical numerical result also requires its exact data, checkpoints and
recorded protocol; installing the package alone does not reproduce that run.
