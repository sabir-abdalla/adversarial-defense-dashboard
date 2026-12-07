# Creates .venv and installs the backend dependencies.
#
# Usage: pwsh -NoProfile -File scripts/setup-dev.ps1
#
# Some Windows Python builds ship a venv without pip (`ensurepip` can fail under
# restricted tokens). In that case the script falls back to installing straight
# into the venv's site-packages with the system interpreter's pip.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv"
$requirements = Join-Path $root "backend\requirements.txt"

if (-not (Test-Path $venv)) {
    Write-Host "Creating virtual environment in $venv"
    python -m venv $venv
}

$python = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment is incomplete: $python is missing. Delete .venv and retry."
}

$sitePackages = Join-Path $venv "Lib\site-packages"
if (Test-Path (Join-Path $sitePackages "pip")) {
    Write-Host "Installing backend dependencies with the venv pip"
    & $python -m pip install --upgrade pip
    & $python -m pip install -r $requirements
} else {
    Write-Host "venv has no pip; installing into $sitePackages with the system pip"
    python -m pip install --target $sitePackages -r $requirements
}

& $python -c "import torch, fastapi, PIL, numpy; print(f'torch {torch.__version__} / fastapi {fastapi.__version__} / pillow {PIL.__version__}')"
Write-Host ""
Write-Host "Backend ready. Next steps:"
Write-Host "  1. pwsh -NoProfile -File scripts/train-models.ps1   (if backend/ml/saved_models is empty)"
Write-Host "  2. cd backend; ..\\.venv\\Scripts\\python.exe -m uvicorn main:app --reload --port 8000"
