# Builds the dashboard for GitHub Pages and publishes it to the gh-pages branch.
#
# The Pages site is a static build served from /<repo>/, so two values are baked
# in at build time: the asset base path and the API's absolute URL. Neither is a
# secret - the API URL is public.
#
# Usage: pwsh -NoProfile -File scripts/deploy-frontend.ps1

param(
    [string]$ApiBaseUrl = "https://adversarial-defense-api-f2px.onrender.com/api",
    [string]$BasePath = "/adversarial-defense-dashboard/"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$repoUrl = "https://github.com/sabir-abdalla/adversarial-defense-dashboard.git"
$publish = Join-Path $root ".tmp\gh-pages-publish"

Push-Location (Join-Path $root "frontend")
try {
    $env:VITE_BASE_PATH = $BasePath
    $env:VITE_API_BASE_URL = $ApiBaseUrl
    npm ci
    npm run build
}
finally {
    Pop-Location
}

if (Test-Path $publish) { Remove-Item -Recurse -Force $publish }
New-Item -ItemType Directory -Force -Path $publish | Out-Null
Copy-Item (Join-Path $root "frontend\dist\*") $publish -Recurse
Set-Content (Join-Path $publish ".nojekyll") -Value "" -NoNewline

# Commit identity for the published build. GitHub's no-reply address keeps a
# personal email out of the repository and out of the commit metadata.
$env:GIT_AUTHOR_NAME = "sabir-abdalla"
$env:GIT_AUTHOR_EMAIL = "330533127+sabir-abdalla@users.noreply.github.com"
$env:GIT_COMMITTER_NAME = $env:GIT_AUTHOR_NAME
$env:GIT_COMMITTER_EMAIL = $env:GIT_AUTHOR_EMAIL

Push-Location $publish
try {
    git init -q -b gh-pages
    git add -A
    git commit -q -m "Deploy static dashboard build"
    git remote add origin $repoUrl
    git push -q origin gh-pages --force
}
finally {
    Pop-Location
}

Write-Host "Published to https://sabir-abdalla.github.io/adversarial-defense-dashboard/"
