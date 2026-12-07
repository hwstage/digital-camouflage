# Code map

Module paths are stable so recorded commands and imports remain usable. Python
files are formatted consistently; vendored code is excluded from formatting.

| Area | Files |
| --- | --- |
| Shared paths, seeds, hashes | `config.py`, `resources.py` |
| Data and split preparation | `data.py`, `inria.py`, `environment_data.py` |
| TC-EGA numerical adapter | `tcega.py`, `_vendor/tcega/` |
| TC-EGA training | `tcega_epochs.py`, `tcega_upstream.py`, `tcega_training.py` |
| TC-EGA experiments | `tcega_color.py`, `tcega_repeat*.py`, `tcega_perspective.py`, `tcega_contrast_resolution.py` |
| Tile bank and losses | `advtiles.py` |
| Human renderer and detector adapter | `advtiles_render.py` |
| Full-range and distance training | `advtiles_train.py`, `advtiles_distance_train.py` |
| Expert selection and joint refinement | `advtiles_crossbreed*.py`, `advtiles_initialization.py` |
| Matched continuation controls | `advtiles_control*.py`, `advtiles_seed_control*.py`, `advtiles_checked_*.py` |
| Held-out evaluation and statistics | `advtiles_verification_eval.py`, `advtiles_verification_stats.py` |
| Photo input, compositing, evaluation | `photo_pipeline.py` |
| Early 2D baseline | `cli.py`, `engine.py`, `model.py`, `patch.py`, `metrics.py` |

`scripts/` contains setup and input preparation plus a small set of recorded
orchestration tools. Date-specific slide builders, photo-ID-specific retry
scripts, server administration helpers, and report packaging scripts were left
in the private research workspace.

Some historical report generators retain their original Korean narrative. The
public documentation, new photo-tool interface, and examples are in English.
Report filenames and JSON fields used by the training code have not been renamed.

The training algorithms and vendor numerical code were not rewritten during
publication cleanup. Source formatting changes file hashes, so old resume guards
may reject this tree. Use the original recorded snapshot for historical resumes.
