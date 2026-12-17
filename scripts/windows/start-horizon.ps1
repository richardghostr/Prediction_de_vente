<#
.SYNOPSIS
  Démarre Horizon nativement sous Windows (sans Docker) : API FastAPI + worker d'entraînement.
.DESCRIPTION
  Écoute uniquement sur 127.0.0.1. Configuration économique par défaut :
  HORIZON_MAX_WORKERS=1, HORIZON_NUMERIC_THREADS=1, HORIZON_PERSISTENT_QUEUE=1.
  -Light       : mode consultation léger, sans préparation en arrière-plan de tous les espaces (HORIZON_WARMUP=0).
  -NoWorker    : API seule (les entraînements restent en file jusqu'au démarrage d'un worker).
  -WorkspacesDir : autre racine d'espaces (recette avec données synthétiques).
  -MinFreeMB   : mémoire disponible minimale pour démarrer (défaut 700 Mo ; -Force pour passer outre).
#>
param(
    [int]$Port = 8000,
    [switch]$Light,
    [switch]$NoWorker,
    [string]$WorkspacesDir,
    [int]$MinFreeMB = 700,
    [int]$ReadyTimeoutSec = 120,
    [switch]$Force
)
. "$PSScriptRoot\HorizonCommon.ps1"

if (-not (Test-Path $script:HorizonPython)) { throw "Environnement absent. Lancez d'abord : setup-horizon.bat" }
if (-not (Test-HorizonVenvCurrent)) {
    throw "Les dépendances ont changé depuis la dernière installation. Lancez : setup-horizon.bat"
}

$api = Get-HorizonOwnedProcess 'api'
$worker = Get-HorizonOwnedProcess 'worker'
if ($api -or $worker) {
    Write-HorizonWarn "Horizon tourne déjà (API PID $(if ($api) { $api.Id } else { '-' }), worker PID $(if ($worker) { $worker.Id } else { '-' }))."
    Write-HorizonInfo "Adresse : http://127.0.0.1:$Port   (état : status-horizon.bat ; arrêt : stop-horizon.bat)"
    exit 0
}
if (-not (Test-HorizonPortFree $Port)) {
    throw "Le port $Port est déjà utilisé par un autre programme. Libérez-le ou utilisez -Port."
}
$free = Get-HorizonAvailableMemoryMB
if ($free -lt $MinFreeMB) {
    if (-not $Force) { throw "Mémoire disponible insuffisante : $free Mo (< $MinFreeMB Mo). Fermez des applications ou utilisez -Force." }
    Write-HorizonWarn "Mémoire disponible faible : $free Mo."
}

Set-HorizonEnvironment -Port $Port -Light:$Light -WorkspacesDir $WorkspacesDir
New-Item -ItemType Directory -Force -Path $script:HorizonRunDir, $script:HorizonLogDir | Out-Null
Remove-Item -LiteralPath $script:HorizonStopFile -ErrorAction SilentlyContinue
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'

$apiArgs = @('-m', 'uvicorn', 'src.serve.api:app', '--host', '127.0.0.1', '--port', "$Port", '--no-access-log')
$apiProcess = Start-Process -FilePath $script:HorizonPython -ArgumentList $apiArgs -WorkingDirectory $script:HorizonRoot `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $script:HorizonLogDir "api-$stamp.out.log") `
    -RedirectStandardError (Join-Path $script:HorizonLogDir "api-$stamp.err.log")
Save-HorizonState 'api' $apiProcess 'src.serve.api:app' @{ port = $Port; light = [bool]$Light; workspaces_dir = $env:WORKSPACES_DIR }
Write-HorizonInfo "API lancée (PID $($apiProcess.Id)), attente de disponibilité…"

if (-not $NoWorker) {
    $workerProcess = Start-Process -FilePath $script:HorizonPython -ArgumentList @('-m', 'src.workspace.queue_worker') `
        -WorkingDirectory $script:HorizonRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $script:HorizonLogDir "worker-$stamp.out.log") `
        -RedirectStandardError (Join-Path $script:HorizonLogDir "worker-$stamp.err.log")
    Save-HorizonState 'worker' $workerProcess 'src.workspace.queue_worker' @{ workspaces_dir = $env:WORKSPACES_DIR }
    Write-HorizonInfo "Worker lancé (PID $($workerProcess.Id))."
}

$deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
$apiReady = $false
$workerReady = [bool]$NoWorker
try {
    while ((Get-Date) -lt $deadline) {
        if ($apiProcess.HasExited) { break }
        if (-not $apiReady -and (Invoke-HorizonHttp "http://127.0.0.1:$Port/health/ready") -eq 200) { $apiReady = $true }
        if (-not $workerReady) {
            $summary = Get-HorizonQueueSummary
            if ($summary -and $summary.exists -and $summary.dispatcher_ready) { $workerReady = $true }
        }
        if ($apiReady -and $workerReady) { break }
        Start-Sleep -Milliseconds 700
    }
} catch {
    # Aucun processus orphelin : tout incident pendant l'attente arrête ce qui vient d'être lancé.
    Write-HorizonWarn "Démarrage interrompu : $($_.Exception.Message)"
    & "$PSScriptRoot\stop-horizon.ps1" -Force | Out-Null
    exit 1
}

if (-not $apiReady) {
    Write-HorizonWarn "L'API n'a pas répondu à /health/ready. Journal : $script:HorizonLogDir\api-$stamp.err.log"
    & "$PSScriptRoot\stop-horizon.ps1" -Force | Out-Null
    exit 1
}
if (-not $workerReady) {
    Write-HorizonWarn "Le worker n'est pas prêt. Journal : $script:HorizonLogDir\worker-$stamp.err.log"
    exit 2
}
Write-HorizonInfo ("Horizon est prêt" + $(if ($Light) { ' (mode léger)' } else { '' }) + " : http://127.0.0.1:$Port")
