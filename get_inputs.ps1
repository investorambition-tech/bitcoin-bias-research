# Download the reproduction inputs for the 2009-2023 study frame.
# Verified against the checksum published in DATA.md; fails closed on mismatch.
$ErrorActionPreference = "Stop"

$name    = "btc-bias-repro-inputs-2009-2023.zip"
$url     = "https://github.com/investorambition-tech/bitcoin-bias-research/releases/download/v1.0.0/$name"
$sha256  = "f43d0fb7e42e527cb8636b5e9030732813aff515363f848df8bfc222a8848e80"
$zip     = Join-Path (Get-Location) $name

if (-not (Test-Path "src\01_build_frame.py")) {
    throw "Run this script from the repository root (the folder containing src\ and run_all.ps1)."
}

Write-Host "Downloading $name (156 MB) ..."
Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing

$actual = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $sha256) {
    Remove-Item $zip -Force
    throw "SHA-256 mismatch: got $actual"
}
Write-Host "Checksum OK: $actual"

Expand-Archive -Path $zip -DestinationPath (Get-Location) -Force
Remove-Item $zip -Force

Write-Host "Inputs ready: data/verified, data/processed/BIAS_CONTROL_V1, results/DATA_DEBIAS_V2_STAGE_BF"
Write-Host "Next: .\run_all.ps1"
