# Pinned TC-EGA numerical components

Source: https://github.com/WhoTHU/Adversarial_Texture

Commit: `87553e84d21a1ce707d2cd89ffb2a8db32753757`.

The upstream MIT license is preserved in `LICENSE`. `provenance.json` records
Git blob IDs, upstream SHA-256 values and local file hashes. `compatibility.patch`
contains the complete textual changes from the copied upstream files.

Compatibility changes are limited to package-relative imports, string equality,
Pillow image-format detection in place of removed `imghdr`, and explicit
`align_corners=False` / `meshgrid(indexing='ij')` matching the upstream runtime's
defaults. These files are excluded from project-wide style rewrites.

The original numerical generator, toroidal crop, TPS, patch transformer,
YOLOv2 decode and class-agnostic NMS are used by `camouflage.tcega` and
`camouflage.tcega_training`. Their surrounding data/cache/reporting code is a new
project integration, not the untouched upstream command-line script.

Reproduction differences to retain when reporting results:

- Windows, Python 3.13, PyTorch 2.9.1+cu128, modern Pillow/torchvision.
- Deterministic sorted image IDs and explicitly recorded evaluation seeds;
  upstream uses filesystem order grouped by extension and does not set a seed.
- Native loops rather than ten-worker upstream DataLoaders.
- Empty pseudo-label sets are padded entirely with -1; they never receive a patch.
- Undefined AP is recorded as null rather than NaN.
- Manual-GT metrics are additional and separate from upstream pseudo-GT PR/AP.
- `tcega_training` retains bounded cyclic-subset smoke/resume checks.
  `tcega_epochs` adds complete shuffled epochs with the final partial batch,
  epoch-boundary optimizer/scheduler/RNG resume, and resource sampling.
  Its deterministic order differs from upstream multiworker DataLoaders.
- The epoch runner omits empty-label images only from the detection loss
  (upstream max-IoU is undefined for these); generator MI loss remains active.
  A latent batch with no detection gradient is explicitly logged and skipped.
  The full upstream 2,000+2,000-epoch schedule has not been executed.

Only the three numerical assets needed for the current path are downloaded by
`scripts/prepare_tcega.py`; they are excluded from Git. Upstream sources cite the
adversarial-yolo implementation on which the repository is based; preserve these
source notices when redistributing the vendored code.
