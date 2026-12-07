#!/usr/bin/env bash
# Usage: bash scripts/setup.sh [base|advtiles] [Python version/path]
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-base}"
python_version="${2:-3.13}"
case "$profile" in
  base) requirements=requirements-linux-cu128.lock ;;
  advtiles) requirements=requirements-advtiles-server.lock ;;
  *) echo 'Profile must be base or advtiles' >&2; exit 2 ;;
esac
command -v uv >/dev/null || { echo 'Install uv first: python3 -m pip install --user uv' >&2; exit 1; }
export UV_CACHE_DIR="$PWD/.cache/uv"
if [ ! -x .venv/bin/python ]; then
  uv venv --python "$python_version" .venv
fi
uv pip sync --python .venv/bin/python --torch-backend cu128 --strict "$requirements"
.venv/bin/python -c 'import torch, camouflage; print("Torch:",torch.__version__,"CUDA:",torch.cuda.is_available()); print("Code:",camouflage.__file__)'
echo 'Environment ready. No datasets downloaded and no training started.'
if [ "$profile" = advtiles ]; then
  echo 'Next: python scripts/install_data.py advtiles (see README for CUDA build tools).'
fi
