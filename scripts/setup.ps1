param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:UV_CACHE_DIR = Join-Path $projectRoot '.cache\uv'
uv venv --python $Python .venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
uv pip install --python .venv\Scripts\python.exe --torch-backend cu128 torch==2.9.1+cu128 torchvision==0.24.1+cu128
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
# Synchronize every runtime/development version, keeping the CUDA wheel source explicit.
uv pip sync --python .venv\Scripts\python.exe --torch-backend cu128 --strict requirements-windows-cu128.lock
if ($LASTEXITCODE -ne 0) { throw 'Locked project installation failed' }
Write-Output 'Ready. Run .venv\Scripts\python.exe -m camouflage doctor, then prepare.'
