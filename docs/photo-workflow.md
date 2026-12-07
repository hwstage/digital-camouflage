# Photo workflow

Photo edits are a separate application study. They are not additional training
images and do not reproduce a 3D UV projection.

## Mask preparation

The historical workflow corrected EXIF orientation, retained the whole frame,
and cropped the designated person for SegFormer clothing segmentation. Upper and
lower garment regions were reviewed manually. Boundaries, shoulders, hands,
railings, and other foreground people needed corrections. Wide trousers were
sometimes assigned another clothing label; this was handled only after reviewing
the target crop, not by treating every such label as trousers.

The public utility starts from that **reviewed binary garment mask**. It does not
claim to automate segmentation review. The mask must have the same dimensions as
the orientation-corrected image: white for editable clothing, black elsewhere.

```bash
python -m camouflage.photo_pipeline prepare \
  --image private/photo.png --mask private/garment-mask.png \
  --canvas 1024 1536 --output outputs/photo_input
```

The image must already fit within the requested canvas. The utility pads without
rescaling, saves the crop coordinates, produces a transparent-region API mask,
and hashes the prepared inputs. It does not upload anything.

## External editing

Use the prepared input, API mask, and shirt/trouser reference textures with your
chosen image editor. A neutral reference-transfer prompt is in
[`examples/clothing-edit-prompt.txt`](../examples/clothing-edit-prompt.txt).

The historical experiments used an external OpenAI image-editing workflow. That
service integration and its session-specific model identifier are not packaged
as a portable API client. Record the provider, model, prompt, quality, dimensions,
input hashes, and output hashes for any new run. Preserve every first-pass output
and record retries separately. Do not select the best-looking repeat after seeing
the detection scores.

The same prompt and reference do not fix motif scale, pattern arrangement, or
anatomy. Inspect the raw output before using detector results as evidence about
the learned texture.

## Restore the original outside clothing

```bash
python -m camouflage.photo_pipeline compose \
  --prepared outputs/photo_input --generated private/raw-edit.png \
  --output outputs/photo_composite
```

The generated canvas must have the recorded dimensions. The tool removes padding,
feathers inward by 0.5 pixels, and restores all pixels outside the reviewed mask.
`integrity.json` records the changed-pixel counts and hashes. No resize is hidden
inside this step.

## Paired YOLO evaluation

Install the pinned YOLOv5 source and weights using the AdvTiles input installer.
Provide the target box in **orientation-corrected, original-frame pixels**:

```bash
python -m camouflage.photo_pipeline evaluate \
  --original outputs/photo_input/original.png \
  --edited outputs/photo_composite/edited.png \
  --target-box 200 100 650 1300 --device cpu \
  --output outputs/photo_evaluation
```

The example coordinates are placeholders; use a reviewed box for your image.
The output includes `original-detections.png`, `edited-detections.png`, and
`evaluation.json`. Green boxes meet the confidence threshold; orange boxes show
a retained lower-confidence target match. Magenta marks the strongest
center-inside candidate when full-target matching fails. The gray box is the
manual target.

Defaults match the historical photo protocol: 416×416 letterboxing, person class
must win the class argmax, candidate floor 0.001, NMS IoU 0.45, match IoU 0.5, and
confidence threshold 0.5. The unchanged detector uses objectness × person-class
probability as its score.

`matched: null` means no box passed the target IoU rule. `aggregate_score: 0` in
that case is bookkeeping, not a predicted zero confidence. The center-inside
candidate is a diagnostic; it can also belong to an overlapping person and needs
visual review. A below-threshold edited image counts toward attack success only
if its original image was detected.

## Public example figures

The [Experimental results](experimental-results.md) contains selected
face-redacted comparisons. Redaction was applied after evaluation: boxes and
scores refer to the unredacted experimental inputs. Re-evaluating a mosaiced
image would be a different experiment.

The public figures are listed by exact path and SHA-256 in
`docs/assets/experiment-results/manifest.json`. The release check permits only
those reviewed PNG files; unlisted photographs, raw API outputs and participant
masks remain excluded. This manifest tracks the review decision and file
integrity; it is not an automated guarantee of anonymization.
