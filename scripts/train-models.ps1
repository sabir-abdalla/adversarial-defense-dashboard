# Trains the standard model, hardens it, then regenerates metrics + samples.
#
# Usage: pwsh -NoProfile -File scripts/train-models.ps1 [-Epochs 8] [-DefenseEpochs 3]
param(
    [int]$Epochs = 8,
    [int]$DefenseEpochs = 3,
    [int]$TestLimit = 2000,
    [int]$Threads = 8
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Missing $python - run scripts/setup-dev.ps1 first."
}

$env:PYTHONPATH = Join-Path $root "backend"
Push-Location (Join-Path $root "backend")
try {
    Write-Host "== Training the standard model ($Epochs epochs) ==" -ForegroundColor Cyan
    & $python -m ml.train_base --epochs $Epochs --test-limit $TestLimit --threads $Threads
    if ($LASTEXITCODE -ne 0) { throw "Base training failed (exit $LASTEXITCODE)." }

    Write-Host "== Adversarial training ($DefenseEpochs epochs) ==" -ForegroundColor Cyan
    & $python -m ml.defense --epochs $DefenseEpochs --test-limit $TestLimit --threads $Threads
    if ($LASTEXITCODE -ne 0) { throw "Adversarial training failed (exit $LASTEXITCODE)." }

    Write-Host "== Evaluating both models ==" -ForegroundColor Cyan
    & $python -m ml.evaluate --test-limit $TestLimit
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed (exit $LASTEXITCODE)." }
}
finally {
    Pop-Location
}

Write-Host "Done. Artifacts are in backend/ml/saved_models." -ForegroundColor Green
