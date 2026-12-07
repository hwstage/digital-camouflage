# Release contents

This tree is prepared for a source-code GitHub repository. It contains code,
tests, installation scripts, public input revisions, split metadata, English
documentation and selected figures for the experimental results report. It does
not include datasets, model weights, checkpoints, raw participant photographs,
full generated-edit sets, API logs or credentials.

The figure manifest at `docs/assets/experiment-results/manifest.json` identifies
the reviewed textures, synthetic renders, chart and face-redacted photo figures.
The release checker allows these exact PNG hashes only; other image files are
rejected. Photo redaction was performed after evaluation, so displayed detector
scores refer to the original experimental inputs.

The original research workspace is retained separately. Date-specific reporting
and presentation scripts are not part of the public entry points. Historical
module names and tested orchestration dependencies are retained where changing
them would break recorded commands.

No GitHub repository has been created or pushed by this packaging step. To use
the folder as a new repository, inspect the staged files before the first commit:

```bash
git init -b main
git add .
git diff --cached --stat
python scripts/check_release.py
git commit -m "Add digital camouflage research code"
```

Add the remote of your choice afterward. No account, repository URL, author list,
or project-wide license is invented here. The team still needs to choose a
license for its original code before presenting this as an open-source release.
Existing third-party licenses must be preserved regardless of that choice.

The archive manifest records file sizes and SHA-256 hashes. It is an integrity
record, not a signature. `python scripts/verify_distribution.py` verifies the
packaged snapshot; it will report intentional source edits as changed files.
