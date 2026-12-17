<#
.SYNOPSIS
  Prépare (ou vérifie) l'environnement Python d'Horizon, hors du dépôt : %LOCALAPPDATA%\Horizon\venv.
.DESCRIPTION
  - Ne modifie jamais l'installation Python globale : crée un environnement virtuel dédié.
  - N'installe rien si l'environnement correspond déjà aux fichiers requirements (empreinte enregistrée).
  - -RuntimeOnly : dépendances d'exécution seulement (requirements.lock), sans pytest ni flake8.
  - -Python : interpréteur de base à utiliser (sinon : py -3.14, py -3.11, puis python du PATH).
#>
param(
    [switch]$RuntimeOnly,
    [switch]$Force,
    [string]$Python
)
. "$PSScriptRoot\HorizonCommon.ps1"

function Find-BasePython {
    if ($Python) { return $Python }
    foreach ($version in @('3.14', '3.13', '3.12', '3.11')) {
        try {
            $exe = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
        } catch { }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "Aucun Python 3.11+ trouvé. Installez Python 3.11 ou plus récent depuis python.org."
}

$expected = if ($RuntimeOnly) { Get-HorizonRequirementsHash -RuntimeOnly } else { Get-HorizonRequirementsHash }
if (-not $Force -and (Test-Path $script:HorizonStamp) -and ((Get-Content $script:HorizonStamp -Raw).Trim() -eq $expected)) {
    Write-HorizonInfo "Environnement déjà à jour : $script:HorizonVenv"
    & $script:HorizonPython -m pip check
    exit $LASTEXITCODE
}

if (-not (Test-Path $script:HorizonPython)) {
    $base = Find-BasePython
    Write-HorizonInfo "Création de l'environnement avec $base"
    New-Item -ItemType Directory -Force -Path $script:HorizonHome | Out-Null
    & $base -m venv $script:HorizonVenv
    if ($LASTEXITCODE -ne 0) { throw "Création du venv impossible." }
}

$arguments = @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', (Join-Path $script:HorizonRoot 'requirements.lock'))
if (-not $RuntimeOnly) { $arguments += @('-r', (Join-Path $script:HorizonRoot 'requirements-dev.txt')) }
Write-HorizonInfo "Installation des dépendances (versions épinglées)…"
& $script:HorizonPython @arguments
if ($LASTEXITCODE -ne 0) { throw "Installation des dépendances échouée." }
& $script:HorizonPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check signale des dépendances incohérentes." }
Set-Content -Path $script:HorizonStamp -Value $expected -Encoding ASCII
Write-HorizonInfo "Environnement prêt : $script:HorizonPython"
