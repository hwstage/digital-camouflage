# Release validation

Checked on 7 December 2026 on Windows, using the existing Python 3.13 research
environment. Tests imported `camouflage` from this release's `src/` directory,
not from the original workspace. The release tree contained no datasets or
downloaded detector weights.

| Check | Result |
| --- | --- |
| `pytest -q -m 'not gpu'` | 211 passed |
| `ruff check src tests scripts` | Passed |
| `ruff format --check src tests scripts` | 96 files already formatted |
| Python syntax-tree comparison against the packaging inputs | 108 files matched |
| Vendored files compared byte for byte | 18 files unchanged |
| JSON and TOML parsing | Passed |
| Local Markdown link targets | Passed |
| Release content policy check | Passed |

The syntax-tree comparison confirms that formatting did not change executable
Python statements. It includes the new photo utility and release-policy tests;
it is not a claim that these new files existed in earlier experiment snapshots.

CLI help was checked for `camouflage.photo_pipeline`, `camouflage.tcega_epochs`,
`camouflage.advtiles_train`, and `scripts/run_advtiles_parent_seed.py`.

The tests cover training and evaluation contracts, checkpoint handling, data
splits, numerical utilities, and the new photo-processing functions. Photo tests
use synthetic images to check mask geometry, unchanged pixels outside clothing,
input integrity, target matching, and partial-detection diagnostics.

No full training run, fresh dependency installation, dataset download, paid image
API call, or real-photo detector run was performed for this cleanup. GPU rendering
and the GitHub Actions workflow were not rerun. The workflow is included for
checks after the repository is published.

`distribution-manifest.json` records the source snapshot's file hashes. Run
`python scripts/verify_distribution.py` after unpacking to check its integrity.
