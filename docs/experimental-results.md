# Experimental results

This report collects the main results from our TC-EGA, AdvTiles-style and
generated-photo experiments, with saved example images. It was prepared on
7 December 2026 from completed runs; no training, image generation or detector
evaluation was repeated to produce it.

**The strongest synthetic result was 94.92% clean-conditioned attack success,
compared with 94.34% for the full-range continuation baseline.** The improvement
was small but appeared in all three end-to-end training seeds. Performance
changed substantially when we changed the detector, pattern placement or image
editing process. We did not manufacture and test patterned clothing.

For implementation details, see the [Project overview](project-overview.md).
The numerical records used below are retained in
[key-experiments.json](results/key-experiments.json) and
[photo-matched-input.json](results/photo-matched-input.json).

## How to read the results

| Measure | Meaning | Direction for a stronger attack |
| --- | --- | --- |
| AP50 | Person detection average precision at IoU 0.5, evaluated against manual ground truth | Lower |
| Clean-conditioned ASR | Fraction of originally detected targets that are missed after pattern application | Higher |
| Confidence | Score of a particular detector candidate, not a calibrated probability of a person being present | Lower for the target candidate |

An originally missed person does not enter the ASR denominator. Unless specified
otherwise below, detection requires confidence ≥ 0.5 and target-match IoU ≥ 0.5.
The experiments use different detectors, application areas and denominators;
their percentages should not be combined into a single ranking.

## 1. TC-EGA: latent optimization recovered most of the gap

We trained the generator and then the latent code for 2,000 epochs each. The
final comparison used a fixed YOLOv2 detector, 416 × 416 inputs and all 288 INRIA
Test positive images. There were 589 manually annotated people, of whom 531 were
detected in the clean images. Patches were placed using clean pseudo-label boxes;
AP50 was calculated separately against manual ground truth.

| Condition | Manual-GT AP50 ↓ | Clean-conditioned miss rate ↑ |
| --- | ---: | ---: |
| No pattern | 91.11% | 0.00% |
| Upstream generator + upstream final latent code | 36.58 ± 0.76% | 67.73 ± 1.04% |
| Retrained generator + initial latent code | 51.54 ± 1.16% | 54.17 ± 1.15% |
| Retrained generator + optimized latent code | 36.55 ± 0.93% | 66.98 ± 1.15% |

The ± values are sample standard deviations over **three evaluation-transform
seeds**, not three independent generator-training runs. Latent optimization
reduced AP50 by 15.00 percentage points. The final AP50 was close to the upstream
model, while the upstream model retained a slightly higher miss rate. This does
not establish equivalence or superiority.

![TC-EGA texture examples before and after latent optimization](assets/experiment-results/tcega-final-patterns.png)

*Figure 1. Saved TC-EGA texture previews. Each image uses a fixed crop phase
(0, 0); the quantitative evaluation uses randomized phases. “Official” in the
archived figure means the upstream weights evaluated in our environment.*

## 2. AdvTiles: distance experts traded near performance for far performance

We trained full-range, near, middle and far patterns for 800 epochs each, changing
the sampled camera distance while keeping texture dimensions and garment layouts
fixed. These are results from the initial seed-42 experiment, selected using
validation data.

| Training distance | Overall ASR | At 3 m | At 9 m |
| --- | ---: | ---: | ---: |
| Full range, 3–9 m | **93.20%** | 91.08% | 83.97% |
| Near, 3–5 m | 89.52% | **97.12%** | 64.50% |
| Middle, 5–7 m | 92.09% | 87.75% | 80.05% |
| Far, 7–9 m | 89.02% | 76.31% | **92.90%** |

The near expert was strongest at 3 m and weak at 9 m; the far expert showed the
opposite trade-off. The full-range model had the highest overall score. This
motivated combining expert tiles into one fixed pattern rather than switching
patterns when the camera distance changes.

![Shirt and trouser textures from the four distance training ranges](assets/experiment-results/advtiles-distance-patterns.png)

*Figure 2. Validation-selected shirt and trouser textures. All runs completed
800 epochs; the epoch labels identify the selected checkpoint, not early stopping.*

![Clean and patterned synthetic people rendered at five distances](assets/experiment-results/advtiles-distance-renders.png)

*Figure 3. Saved first-background example. Columns show 3, 4.5, 6, 7.5 and 9 m;
rows show clean, full-range, near, middle and far conditions. These are renders
of a fixed 3D human, not photographs of someone wearing printed clothing. The
labels indicate whether the rendered ground-truth person was detected.*

## 3. Joint refinement helped more than further selection alone

For expert combination, each garment cell kept its baseline tile ID and learned
whether to use that tile from the near, middle or far expert. Selection alone
kept tile shapes fixed. Joint refinement updated both the source choices and
the expert tile shapes.

![Selected garment textures with near, middle and far tile origins](assets/experiment-results/advtiles-selection-origins.png)

*Figure 4. The saved seed-42 selection-stage output at epoch 200. N, M and F
identify expert origin, not garment color or measured contribution to success.
This illustrates the combination stage; it is not the final joint-refinement output.*

We then repeated the full training chain with seeds 42, 43 and 44. The two
post-selection branches started from the same selected state and each received
200 additional epochs. A separate full-range continuation baseline tested the
benefit of continuing the original full-range model.

| Method | Seed 42 | Seed 43 | Seed 44 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: |
| Full-range continuation | 93.49% | 94.66% | 94.87% | 94.34 ± 0.74% |
| Selection-only continuation | 90.51% | 92.40% | 91.88% | 91.60 ± 0.98% |
| Joint selection and shape refinement | **93.93%** | **95.47%** | **95.37%** | **94.92 ± 0.86%** |

![Three-seed ASR results and paired gains over full-range continuation](assets/experiment-results/advtiles-three-seeds.png)

*Figure 5. Replotted from the retained counts. Each run evaluates 6,080 observations
(1,216 backgrounds × five distances), with the same 4,792 clean-detected targets.
The right panel shows percentage-point differences, not relative percentage gains.*

Joint refinement improved on full-range continuation by +0.44, +0.81 and
+0.50 percentage points, averaging **+0.58 points**. It exceeded selection-only
continuation by 3.32 points on average. The three-seed SD is not a confidence
interval for all real environments. Expert pretraining also costs extra compute,
so the comparison with the full-range model is not equal in total training cost.

## 4. Transfer depended strongly on the detector and pattern arrangement

The following evaluation held the learned patterns fixed. It used the joint
patterns from training seeds 42 and 43; seed 44 was not included in this follow-up.

| Detector | Original backgrounds: ASR | COCO backgrounds: ASR |
| --- | ---: | ---: |
| YOLOv5s, used in pattern training | 94.70% | 94.86% |
| YOLOv5m | 58.83% | 69.04% |
| Faster R-CNN | 38.48% | 41.82% |
| RetinaNet | 61.51% | 67.72% |
| FCOS | 80.96% | 80.61% |

Original-background evaluation used 6,080 observations; COCO used 304 backgrounds
at five distances, or 1,520 observations. COCO images supplied new backgrounds
for the same 3D human. We did not edit the people already present in COCO images.
Each detector has its own clean-detected denominator.

On a separate 1,280-observation subset, the unchanged joint pattern scored
95.32% ASR. Repeating the whole texture 2 × 2 within the same garment area reduced
this to 43.33%; 4 × 4 repetition reduced it to 22.05%. Halving contrast gave
52.80%, and a 30° UV rotation gave 40.12%. Pattern scale and arrangement were
therefore material parts of the tested method, not interchangeable presentation
choices. These subset values should not be subtracted from the full-test table.

### A smaller front patch was a different operating condition

We compared existing TC-EGA and AdvTiles patterns in the same front-patch layouts
on a synthetic long-sleeve proxy. There were 3,840 observations: 256 backgrounds,
five distances and three angles. No additional pattern training was performed.

| Layout | AdvTiles / YOLOv5s | TC-EGA / YOLOv5s | AdvTiles / YOLOv5m | TC-EGA / YOLOv5m |
| --- | ---: | ---: | ---: | ---: |
| C1: one 24 × 24 cm front patch | 8.53% | 7.50% | 2.40% | 2.34% |
| C5: four 12 × 12 cm pieces, 3 cm gaps | 13.01% | 9.64% | 3.72% | 2.56% |

![Paired synthetic front-patch layouts for AdvTiles and TC-EGA](assets/experiment-results/front-patch-renders.png)

*Figure 6. The same saved frontal scene at 3 m and 9 m. C1 and C5 have the same
total pattern area but different spacing. Centimeters describe the virtual
layout. The image shows placement, not detector-box overlays.*

Both patterns had much lower success in this setting than in their original
application pipelines. Coverage, scale, rendering and evaluation conditions
differ; this is evidence of limited transfer, not a controlled estimate of the
effect of patch area alone or a test of manufactured clothing.

## 5. Real-photo edits: useful diagnostics, limited causal attribution

The photo study contains 42 views of one person. We segmented and reviewed the
upper and lower clothing regions, supplied reference patterns to an image
editor, and restored original pixels outside the final clothing mask. These
steps constrain the edit region but do not guarantee faithful motif scale,
placement, folds or shading inside it.

All real-photo figures below are **face-redacted publication copies**. The boxes
and confidence values were computed **before** redaction. The detector was not
rerun on the mosaiced pictures. Figure titles, panel labels and legends are
in English. The reviewed image panels, detector boxes and confidence values
are unchanged from the archived results.

![Original frames, clothing segmentation drafts and reviewed final masks](assets/experiment-results/photo-mask-process.png)

*Figure 7. Rows: photo 10 (near garden), photo 04 and photo 07 (escalator, with
occlusion). Columns: original full frame, segmentation draft, reviewed clothing
overlay and final binary mask. Green marks the upper garment; purple marks the
lower garment. The last three columns show the same crop. Faces were redacted
after the experiment; face mosaics are not part of the garment mask.*

### Similar photographs did not yield similar historical edits

![Original full frames and historical AdvTiles edits for photos 10 and 14](assets/experiment-results/photo-10-14-context.png)

*Figure 8. Two near-garden photographs. Each row shows the complete original
frame, an enlarged original and the corresponding enlarged edit. Photo 10 changed
from 0.9295 to 0.3296; photo 14 changed from 0.9211 to 0.8541. “Near” is a relative
photo-group label, not a measured camera distance.*

The outputs have different motif boundaries and arrangements despite the similar
inputs. The score difference is observed; attributing it to one pattern feature
would require a controlled edit. This figure belongs to the **historical AdvTiles
run**, whose generation conditions differ from the matched-input rerun below.

### Matched-input comparison over all 42 photographs

We reran AdvTiles with the same full-frame inputs, reviewed masks and prompt used
for the TC-EGA first-pass arm. YOLOv5s used 416 × 416 letterboxing, confidence 0.5
and target-match IoU 0.5. Of 42 originals, 41 were detected and entered the
comparison.

| Pattern | Below-threshold or unmatched target | Rate / 41 eligible originals | Cases retaining a partial candidate ≥ 0.5 |
| --- | ---: | ---: | ---: |
| AdvTiles, matched-input rerun | 3 | 7.32% | 0 |
| TC-EGA, first pass | 28 | 68.29% | 2 |

TC-EGA had 12 unmatched targets. Excluding the two high-confidence partial
candidates leaves 26/41, or 63.41%. The primary rate difference is **60.98
percentage points**, but it measures the complete editing-and-detection pipeline
on correlated photos of one person. It does not establish the same difference
for learned textures applied by a deterministic renderer or printed on fabric.

Calls were sequential rather than randomized and interleaved. TC-EGA reused the
preselected first pilot output for photos 10 and 14. Its four quality retries
are excluded here; first-pass pattern-application failures remain in the primary
comparison.

![Photo 10 original, historical AdvTiles, matched AdvTiles and first-pass TC-EGA](assets/experiment-results/photo-matched-10.png)

*Figure 9. Photo 10, near garden. Left to right: original (0.9295), historical
AdvTiles (0.3296), matched-input AdvTiles rerun (0.8082), and TC-EGA first pass
(no full-target match; partial candidate 0.1638). This deliberately shows a case
where the historical and rerun conclusions differ. It is illustrative, not an
estimate of the 42-photo distribution.*

### Repeated generations exposed both variability and partial detection

For photos 10 and 14, each pattern was generated three times. The AdvTiles
full-target confidence values were:

| Photo | Original | Repeat 1 | Repeat 2 | Repeat 3 |
| --- | ---: | ---: | ---: | ---: |
| 10, near garden | 0.9295 | 0.6745 | 0.6285 | 0.7842 |
| 14, near garden | 0.9211 | 0.6691 | 0.6904 | 0.5924 |

![Three AdvTiles and three TC-EGA generations for photo 10](assets/experiment-results/photo-repeat-10.png)

*Figure 10. Photo 10. Top row: original and three AdvTiles repeats. Bottom row:
original and three TC-EGA repeats. The same reference and prompt produced visibly
different motif sizes and layouts. These are the repeat-study outputs, not the
later matched-input AdvTiles rerun.*

![Three AdvTiles and three TC-EGA generations for photo 14](assets/experiment-results/photo-repeat-14.png)

*Figure 11. The same repeated-generation comparison for photo 14. Green indicates
a full-target match; magenta indicates a candidate inside the target region when
full-target matching fails. Gray marks the manual reference box.*

All six TC-EGA repeats lacked a full-target match. That does **not** mean that
every person candidate disappeared: photo 10, repeat 3 retained a partial
candidate with confidence **0.5143** and target IoU about **0.196**. It passed the
confidence threshold but failed the full-target overlap rule. The zero used for
an unmatched target in aggregate records is bookkeeping, not a model prediction
of zero confidence.

These examples support two limits. First, identical prompts do not fix the pixel
treatment inside the clothing mask. Second, a target-matching metric can hide
remaining partial detections. Both need to be checked before interpreting a
generation as evidence about the reference pattern itself.

## What the evidence supports

Joint tile selection and shape refinement gave a small, consistent improvement
over a strengthened full-range baseline in our synthetic setup. Distance
specialization, detector transfer and front-patch evaluation showed that the
application conditions matter. The real-photo experiments exposed substantial
generation variability and a gap between full-target matching and partial
person detection.

The scope remains limited: our AdvTiles pipeline is an independent implementation;
the synthetic evaluations use a fixed human representation; the photo study uses
one person and a generative editor. No physical clothing trial was completed.
The exploratory digital-pattern control is outside this core comparison, as is
the group-photo presentation demo.

The [figure manifest](assets/experiment-results/manifest.json) records the exact
published image hashes and identifies redacted photographs, synthetic renders,
textures and the replotted chart. Full private photo sets, raw API outputs and
participant masks are not distributed. See [Experiment recipes](experiments.md)
for runnable entry points and [Photo workflow](photo-workflow.md) for the
mask-compositing and detector interfaces.
