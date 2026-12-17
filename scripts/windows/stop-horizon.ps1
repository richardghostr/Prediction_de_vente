<#
.SYNOPSIS
  Arrête proprement les processus Horizon lancés par start-horizon.ps1, et eux seuls.
.DESCRIPTION
  Un processus n'est arrêté que si sa propriété est démontrée : PID enregistré, même heure de démarrage,
  même interpréteur et même module dans la ligne de commande.
  Worker : arrêt propre par fichier de demande. Il ne prend plus de nouvelle tâche, termine celles qu'il a
  acceptées, puis sort. Si un entraînement est en cours, l'arrêt attend sa fin (au plus -TimeoutSec).
  -Force : au-delà du délai, le worker est terminé. L'entraînement interrompu est alors marqué comme tel
  par la reprise conservatrice de la file au prochain démarrage.
#>
param(
    [int]$TimeoutSec = 60,
    [switch]$Force
)
. "$PSScriptRoot\HorizonCommon.ps1"

$exitCode = 0
$worker = Get-HorizonOwnedProcess 'worker'
if ($worker) {
    $summary = Get-HorizonQueueSummary
    $active = 0
    if ($summary -and $summary.exists -and $summary.counts) {
        foreach ($state in @('claimed', 'running', 'cancelling')) {
            if ($summary.counts.PSObject.Properties.Name -contains $state) { $active += [int]$summary.counts.$state }
        }
    }
    if ($active -gt 0) { Write-HorizonWarn "$active entraînement(s) en cours : le worker s'arrêtera après leur fin." }
    New-Item -ItemType Directory -Force -Path $script:HorizonRunDir | Out-Null
    Set-Content -Path $script:HorizonStopFile -Value 'stop' -Encoding ASCII
    if ($worker.WaitForExit($TimeoutSec * 1000)) {
        Write-HorizonInfo "Worker arrêté proprement (PID $($worker.Id))."
        Remove-HorizonState 'worker'
    } elseif ($Force) {
        Stop-HorizonTree $worker
        Write-HorizonWarn "Worker terminé de force après $TimeoutSec s (PID $($worker.Id))."
        Remove-HorizonState 'worker'
    } else {
        Write-HorizonWarn "Le worker termine encore un entraînement. Relancez stop-horizon.bat plus tard, ou avec -Force."
        $exitCode = 3
    }
    Remove-Item -LiteralPath $script:HorizonStopFile -ErrorAction SilentlyContinue
} else {
    Remove-HorizonState 'worker'
}

$api = Get-HorizonOwnedProcess 'api'
if ($api) {
    # Uvicorn n'offre pas d'arrêt à distance sous Windows. Les écritures d'état sont atomiques ou
    # journalisées (ING-05), et les imports tournent dans un sous-processus lié au parent (Job Object).
    # Le PID enregistré est le lanceur du venv : l'arbre entier (lanceur + interpréteur) est arrêté.
    Stop-HorizonTree $api
    Write-HorizonInfo "API arrêtée (PID $($api.Id))."
}
Remove-HorizonState 'api'
if ($exitCode -eq 0) { Write-HorizonInfo "Horizon est arrêté." }
exit $exitCode
