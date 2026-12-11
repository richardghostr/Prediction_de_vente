# Run from project root: .\scripts\check_model.ps1
# Lists the usable trained models (a .pkl with its <stem>_config.json).
$artifacts = "models\artifacts"
$configs = Get-ChildItem -Path $artifacts -Filter "*_config.json" -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $artifacts ($_.Name -replace '_config\.json$', '.pkl')) }
if ($configs) {
    Write-Host "OK: Found $($configs.Count) usable model(s) in $artifacts"
    $configs | ForEach-Object { Write-Host "  - $($_.Name -replace '_config\.json$', '.pkl')" }
    Write-Host "You can start Docker: docker compose up --build"
} else {
    Write-Host "NO MODEL in $artifacts - predictions will be naive (flat)."
    Write-Host "Run first: python -m src.models.train"
    exit 1
}
