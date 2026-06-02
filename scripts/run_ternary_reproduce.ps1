$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "[*] Ternary Final 复现: framework3 + best.pt"
python test.py --config configs/ternary_infer.json --checkpoint checkpoints/ternary_best.pt --output results/ternary_final.repro.csv
python verify_reproduce.py --task ternary
