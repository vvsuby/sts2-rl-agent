# Create an isolated venv for sts2-rl-agent (avoids broken Anaconda torch installs).
# Usage (from repo root):  powershell -ExecutionPolicy Bypass -File scripts/setup_venv.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Pip = Join-Path $Root ".venv\Scripts\pip.exe"

& $Py -m pip install --upgrade pip
# CPU wheel: avoids CUDA PATH conflicts on Windows; use cu124 index for GPU if needed.
& $Pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu
& $Pip install -e ".[dev,train]"

Write-Host ""
Write-Host "Setup complete. Activate with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host ""
& $Py -c "import torch; from sb3_contrib import MaskablePPO; print('torch', torch.__version__, 'OK')"
