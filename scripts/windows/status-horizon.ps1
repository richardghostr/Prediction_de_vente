<#
.SYNOPSIS
  Affiche l'état d'Horizon : versions, Git, processus, santé, mémoire, CPU et file d'entraînement.
#>
param([int]$Port = 0)
. "$PSScriptRoot\HorizonCommon.ps1"

function Show-Line([string]$Label, $Value) { Write-Host ("{0,-28} {1}" -f $Label, $Value) }

$python = if (Test-Path $script:HorizonPython) { (& $script:HorizonPython --version) 2>&1 } else { 'absent (lancez setup-horizon.bat)' }
Show-Line 'Python' $python
Show-Line 'Environnement' $(if (Test-HorizonVenvCurrent) { "à jour ($script:HorizonVenv)" } else { 'à réinstaller (setup-horizon.bat)' })
Push-Location $script:HorizonRoot
try {
    $branch = (Invoke-HorizonNativeQuiet 'git' @('rev-parse', '--abbrev-ref', 'HEAD')).Output
    $sha = (Invoke-HorizonNativeQuiet 'git' @('rev-parse', '--short', 'HEAD')).Output
} finally { Pop-Location }
Show-Line 'Branche Git' $branch
Show-Line 'SHA' $sha

foreach ($role in @('api', 'worker')) {
    $process = Get-HorizonOwnedProcess $role
    if ($process) {
        $tree = Get-HorizonProcessTreeIds $process
        $mem = Get-HorizonTreeMemory $process
        Show-Line "$role : PID (arbre)" ($tree -join ', ')
        Show-Line "$role : mémoire (RSS / privée)" ("{0:N0} Mo / {1:N0} Mo" -f $mem.RssMB, $mem.PrivateMB)
        Show-Line "$role : CPU cumulé" ("{0:N1} s" -f $mem.CpuSec)
    } else {
        Show-Line "$role" 'arrêté'
    }
}

$apiState = Get-HorizonOwnedProcess 'api'
if ($apiState) {
    if ($Port -eq 0) {
        $saved = Get-Content (Get-HorizonStatePath 'api') -Raw | ConvertFrom-Json
        $Port = [int]$saved.port
    }
    $live = Invoke-HorizonHttp "http://127.0.0.1:$Port/health/live"
    $ready = Invoke-HorizonHttp "http://127.0.0.1:$Port/health/ready"
    Show-Line 'API santé (live / ready)' "$live / $ready   http://127.0.0.1:$Port"
}

$summary = Get-HorizonQueueSummary
if ($summary -and $summary.exists) {
    $counts = ($summary.counts.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ', '
    Show-Line 'File d''entraînement' $(if ($counts) { $counts } else { 'vide' })
    Show-Line 'Worker prêt (dispatcher)' $summary.dispatcher_ready
} else {
    Show-Line 'File d''entraînement' 'non créée'
}
Show-Line 'Mémoire disponible Windows' ("{0:N0} Mo" -f (Get-HorizonAvailableMemoryMB))
