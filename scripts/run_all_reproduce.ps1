$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

& "$PSScriptRoot\run_binary_reproduce.ps1"
Write-Host ""
& "$PSScriptRoot\run_ternary_reproduce.ps1"
Write-Host ""
python verify_reproduce.py --task all
