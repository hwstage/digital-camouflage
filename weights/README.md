# Model weights

Weights are not distributed. The installer downloads the pinned public inputs
and records their hashes. Training checkpoints belong under `outputs/`.

Do not load checkpoints from an untrusted source. Some official legacy YOLO files
contain Python objects and require PyTorch's non-weights-only loader; the adapter
checks the expected file hash before loading them.
