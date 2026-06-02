$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "[*] Binary Final 复现: framework2 + best_combined.pt"
python test.py --config configs/binary_infer.json --checkpoint checkpoints/binary_best_combined.pt --output results/binary_final.repro.csv
python verify_reproduce.py --task binary
