# Fonctions communes du runtime natif Windows d'Horizon (PowerShell 5.1 compatible).
# Chargé par setup/start/stop/status-horizon.ps1 avec : . "$PSScriptRoot\HorizonCommon.ps1"

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:HorizonRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$script:HorizonHome = if ($env:HORIZON_HOME) { $env:HORIZON_HOME } else { Join-Path $env:LOCALAPPDATA 'Horizon' }
$script:HorizonVenv = if ($env:HORIZON_VENV) { $env:HORIZON_VENV } else { Join-Path $script:HorizonHome 'venv' }
$script:HorizonPython = Join-Path $script:HorizonVenv 'Scripts\python.exe'
$script:HorizonRunDir = Join-Path $script:HorizonHome 'run'
$script:HorizonLogDir = Join-Path $script:HorizonHome 'logs'
$script:HorizonStamp = Join-Path $script:HorizonVenv '.horizon-requirements.sha256'
$script:HorizonStopFile = Join-Path $script:HorizonRunDir 'worker.stop'
$script:HorizonScriptsDir = $PSScriptRoot

function Write-HorizonInfo([string]$Message) { Write-Host "[horizon] $Message" }
function Write-HorizonWarn([string]$Message) { Write-Host "[horizon] ATTENTION : $Message" -ForegroundColor Yellow }

function Get-HorizonRequirementsHash([switch]$RuntimeOnly) {
    $files = @('requirements.lock')
    if (-not $RuntimeOnly) { $files += @('requirements-dev.txt', 'requirements.txt') }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $text = ''
    foreach ($name in $files) {
        # Fins de ligne normalisées : un checkout CRLF (core.autocrlf) et un checkout LF du même commit
        # ont la même empreinte, sans réinstallation inutile.
        $content = [System.IO.File]::ReadAllText((Join-Path $script:HorizonRoot $name)) -replace "`r`n", "`n"
        $bytes = [Text.Encoding]::UTF8.GetBytes($content)
        $text += $name + ':' + ([BitConverter]::ToString($sha.ComputeHash($bytes)) -replace '-', '') + ';'
    }
    if ($RuntimeOnly) { $text += 'runtime-only' }
    return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text))) -replace '-', '')
}

function Test-HorizonVenvCurrent {
    if (-not (Test-Path $script:HorizonPython) -or -not (Test-Path $script:HorizonStamp)) { return $false }
    $stamp = (Get-Content $script:HorizonStamp -Raw).Trim()
    return ($stamp -eq (Get-HorizonRequirementsHash)) -or ($stamp -eq (Get-HorizonRequirementsHash -RuntimeOnly))
}

function Get-HorizonAvailableMemoryMB {
    $os = Get-CimInstance Win32_OperatingSystem
    return [int]($os.FreePhysicalMemory / 1KB)
}

function Get-HorizonStatePath([string]$Role) { return Join-Path $script:HorizonRunDir "$Role.json" }

function Save-HorizonState([string]$Role, [System.Diagnostics.Process]$Process, [string]$Marker, [hashtable]$Extra) {
    New-Item -ItemType Directory -Force -Path $script:HorizonRunDir | Out-Null
    $state = @{ role = $Role; pid = $Process.Id; start_time = $Process.StartTime.ToUniversalTime().ToString('o');
                marker = $Marker; python = $script:HorizonPython; root = $script:HorizonRoot }
    if ($Extra) { foreach ($k in $Extra.Keys) { $state[$k] = $Extra[$k] } }
    $state | ConvertTo-Json | Set-Content -Path (Get-HorizonStatePath $Role) -Encoding UTF8
}

# Renvoie le processus Horizon du rôle donné SEULEMENT si sa propriété est démontrée : PID enregistré,
# même heure de démarrage, même interpréteur et même module dans la ligne de commande.
function Get-HorizonOwnedProcess([string]$Role) {
    $path = Get-HorizonStatePath $Role
    if (-not (Test-Path $path)) { return $null }
    try { $state = Get-Content $path -Raw | ConvertFrom-Json } catch { return $null }
    $process = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
    if ($null -eq $process) { return $null }
    try { $started = $process.StartTime.ToUniversalTime().ToString('o') } catch { return $null }
    if ($started -ne $state.start_time) { return $null }
    $cim = Get-CimInstance Win32_Process -Filter "ProcessId = $($state.pid)" -ErrorAction SilentlyContinue
    if ($null -eq $cim -or $null -eq $cim.CommandLine) { return $null }
    if ($cim.CommandLine -notlike "*$($state.marker)*") { return $null }
    if ($cim.ExecutablePath -and ($cim.ExecutablePath -ne $state.python)) { return $null }
    return $process
}

# Le python.exe d'un venv Windows est un lanceur : l'interpréteur réel est un processus enfant.
# Renvoie les identifiants de l'arbre (racine d'abord), limité aux descendants nés après la racine.
function Get-HorizonProcessTreeIds([System.Diagnostics.Process]$Root) {
    $all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $rootStart = $Root.StartTime
    $ids = New-Object System.Collections.Generic.List[int]
    $ids.Add($Root.Id)
    $i = 0
    while ($i -lt $ids.Count) {
        $parent = $ids[$i]
        foreach ($p in $all) {
            if ($p.ParentProcessId -eq $parent -and -not $ids.Contains([int]$p.ProcessId) -and
                $p.CreationDate -and $p.CreationDate -ge $rootStart.AddSeconds(-1)) {
                $ids.Add([int]$p.ProcessId)
            }
        }
        $i++
    }
    return $ids.ToArray()
}

# Mémoire cumulée de l'arbre : RSS (working set) et mémoire privée, en Mo.
function Get-HorizonTreeMemory([System.Diagnostics.Process]$Root) {
    $rss = 0; $private = 0; $cpu = 0.0
    foreach ($id in (Get-HorizonProcessTreeIds $Root)) {
        $p = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($p) { $rss += $p.WorkingSet64; $private += $p.PrivateMemorySize64; $cpu += $p.TotalProcessorTime.TotalSeconds }
    }
    return [pscustomobject]@{ RssMB = [math]::Round($rss / 1MB); PrivateMB = [math]::Round($private / 1MB); CpuSec = $cpu }
}

# Termine l'arbre d'un processus dont la propriété a déjà été démontrée (enfants d'abord).
function Stop-HorizonTree([System.Diagnostics.Process]$Root) {
    $ids = Get-HorizonProcessTreeIds $Root
    [array]::Reverse($ids)
    foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    $Root.WaitForExit(15000) | Out-Null
}

function Remove-HorizonState([string]$Role) {
    Remove-Item -LiteralPath (Get-HorizonStatePath $Role) -ErrorAction SilentlyContinue
}

function Test-HorizonPortFree([int]$Port) {
    $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -eq $listener)
}

function Invoke-HorizonHttp([string]$Url, [int]$TimeoutSec = 3) {
    try {
        $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec $TimeoutSec
        return [int]$response.StatusCode
    } catch {
        if ($_.Exception.Response) { return [int]$_.Exception.Response.StatusCode }
        return 0
    }
}

function Set-HorizonEnvironment([int]$Port, [switch]$Light, [string]$WorkspacesDir) {
    # Configuration locale « loopback » documentée dans .env.example ; aucune protection désactivée.
    if (-not $env:HORIZON_ENV) { $env:HORIZON_ENV = 'development' }
    if (-not $env:HORIZON_COOKIE_SECURE) { $env:HORIZON_COOKIE_SECURE = '0' }
    if (-not $env:HORIZON_ALLOWED_HOSTS) { $env:HORIZON_ALLOWED_HOSTS = '127.0.0.1,localhost' }
    if (-not $env:HORIZON_MAX_WORKERS) { $env:HORIZON_MAX_WORKERS = '1' }
    if (-not $env:HORIZON_NUMERIC_THREADS) { $env:HORIZON_NUMERIC_THREADS = '1' }
    $env:HORIZON_PERSISTENT_QUEUE = '1'
    $env:HORIZON_STOP_FILE = $script:HorizonStopFile
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    if ($Light) { $env:HORIZON_WARMUP = '0' }
    if ($WorkspacesDir) { $env:WORKSPACES_DIR = $WorkspacesDir }
}

function Invoke-HorizonPython([string[]]$Arguments) {
    Push-Location $script:HorizonRoot
    try { & $script:HorizonPython @Arguments; return $LASTEXITCODE } finally { Pop-Location }
}

# Lance une commande native sans que sa sortie d'erreur ne devienne une exception (PowerShell 5.1).
function Invoke-HorizonNativeQuiet([string]$FilePath, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $FilePath @Arguments 2>$null
        return [pscustomobject]@{ Output = $out; ExitCode = $LASTEXITCODE }
    } finally { $ErrorActionPreference = $previous }
}

function Get-HorizonQueueSummary {
    # Même racine d'espaces que les processus lancés (cas -WorkspacesDir), lue dans l'état enregistré.
    if (-not $env:WORKSPACES_DIR) {
        foreach ($role in @('worker', 'api')) {
            $statePath = Get-HorizonStatePath $role
            if (Test-Path $statePath) {
                try { $saved = Get-Content $statePath -Raw | ConvertFrom-Json } catch { continue }
                if ($saved.PSObject.Properties.Name -contains 'workspaces_dir' -and $saved.workspaces_dir) {
                    $env:WORKSPACES_DIR = $saved.workspaces_dir; break
                }
            }
        }
    }
    Push-Location $script:HorizonRoot
    try {
        $result = Invoke-HorizonNativeQuiet $script:HorizonPython @((Join-Path $script:HorizonScriptsDir 'queue_summary.py'))
        if ($result.ExitCode -ne 0 -or -not $result.Output) { return $null }
        return ($result.Output | Select-Object -Last 1 | ConvertFrom-Json)
    } catch { return $null } finally { Pop-Location }
}
