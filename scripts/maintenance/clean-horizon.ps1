<#
.SYNOPSIS
  Nettoyage prudent des caches régénérables d'Horizon. Par défaut : inventaire seul, rien n'est supprimé.
.DESCRIPTION
  Modes :
    -Mode Inventory (défaut) : liste les éléments supprimables et leur taille.
    -Mode DryRun             : simule la suppression et journalise ce qui serait supprimé.
    -Mode Execute            : supprime, après les mêmes contrôles. Exige qu'Horizon soit arrêté.
  Liste STRICTE de ce qui peut être supprimé (rien d'autre) :
    1. __pycache__, .pytest_cache, .mypy_cache, .ruff_cache dans le dépôt (hors .git, venv, données) ;
    2. %TEMP%\pdv_tests_* : dossiers temporaires de la suite de tests (pipeline.yaml / original / sources) ;
    3. %TEMP%\pytest-of-<utilisateur> : répertoires temporaires de pytest ;
    4. avec -IncludePipCache : cache de téléchargement pip (pip cache purge, aucun paquet désinstallé).
  Jamais supprimés : venv, workspaces, data, models, reports, archive, bases SQLite, .env, .git, branches,
  configuration utilisateur. Tout chemin hors des racines autorisées, tout lien symbolique ou jonction
  (à la racine ou à l'intérieur de l'élément) est refusé et journalisé.
  Aucune tâche planifiée n'est créée par ce script.
.EXAMPLE
  scripts\maintenance\clean-horizon.ps1
  scripts\maintenance\clean-horizon.ps1 -Mode DryRun -IncludePipCache
  scripts\maintenance\clean-horizon.ps1 -Mode Execute
#>
param(
    [ValidateSet('Inventory', 'DryRun', 'Execute')]
    [string]$Mode = 'Inventory',
    [switch]$IncludePipCache
)
. "$PSScriptRoot\..\windows\HorizonCommon.ps1"

$repoRoot = [System.IO.Path]::GetFullPath($script:HorizonRoot).TrimEnd('\') + '\'
$tempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\') + '\'
$allowedRoots = @($repoRoot, $tempRoot)
# Segments de chemin qui interdisent toute suppression, quel que soit l'élément.
$forbiddenSegments = @('.git', 'venv', '.venv', 'workspaces', 'data', 'models', 'reports', 'archive', 'node_modules')

New-Item -ItemType Directory -Force -Path $script:HorizonLogDir | Out-Null
$logPath = Join-Path $script:HorizonLogDir ("clean-{0}-{1}.log" -f $Mode.ToLower(), (Get-Date -Format 'yyyyMMdd-HHmmss'))
function Write-CleanLog([string]$Message) {
    Add-Content -Path $logPath -Value ("{0} {1}" -f (Get-Date -Format 's'), $Message) -Encoding UTF8
}

function Test-ReparsePoint([System.IO.FileSystemInfo]$Item) {
    return [bool]($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

# Contrôle de sûreté d'un élément candidat. Renvoie $null si sûr, sinon la raison du refus.
function Get-RefusalReason([System.IO.DirectoryInfo]$Dir) {
    $full = [System.IO.Path]::GetFullPath($Dir.FullName).TrimEnd('\') + '\'
    $inside = $false
    foreach ($root in $allowedRoots) {
        if ($full.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase) -and $full.Length -gt $root.Length) { $inside = $true }
    }
    if (-not $inside) { return 'hors des racines autorisées' }
    $relative = if ($full.StartsWith($repoRoot, [System.StringComparison]::OrdinalIgnoreCase)) { $full.Substring($repoRoot.Length) } else { $full.Substring($tempRoot.Length) }
    $parents = $relative.TrimEnd('\').Split('\')
    if ($parents.Count -gt 1) {
        foreach ($segment in $parents[0..($parents.Count - 2)]) {
            if ($forbiddenSegments -contains $segment.ToLowerInvariant()) { return "chemin protégé ($segment)" }
        }
    }
    if (Test-ReparsePoint $Dir) { return 'lien symbolique ou jonction' }
    $link = Get-ChildItem -LiteralPath $Dir.FullName -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($link) { return "contient un lien ou une jonction ($($link.FullName))" }
    $protected = Get-ChildItem -LiteralPath $Dir.FullName -Recurse -Force -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '\.(sqlite|sqlite3|db)(-wal|-shm|-journal)?$' -or $_.Name -like '.env*' } | Select-Object -First 1
    if ($protected) { return "contient un fichier protégé ($($protected.Name))" }
    return $null
}

function Get-DirSizeMB([string]$Path) {
    [double]$sum = 0
    foreach ($file in @(Get-ChildItem -LiteralPath $Path -Recurse -Force -File -ErrorAction SilentlyContinue)) { $sum += $file.Length }
    return [math]::Round($sum / 1MB, 1)
}

$candidates = New-Object System.Collections.Generic.List[object]
function Add-Candidate([string]$Category, [System.IO.DirectoryInfo]$Dir) {
    $candidates.Add([pscustomobject]@{ Category = $Category; Path = $Dir.FullName; Dir = $Dir })
}

# 1. Caches Python dans le dépôt (sans descendre dans les répertoires protégés).
$cacheNames = @('__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache')
$stack = New-Object System.Collections.Generic.Stack[System.IO.DirectoryInfo]
$stack.Push((Get-Item -LiteralPath $script:HorizonRoot))
while ($stack.Count -gt 0) {
    $current = $stack.Pop()
    foreach ($child in @(Get-ChildItem -LiteralPath $current.FullName -Directory -Force -ErrorAction SilentlyContinue)) {
        if (Test-ReparsePoint $child) { continue }
        if ($cacheNames -contains $child.Name) { Add-Candidate 'cache Python (dépôt)' $child; continue }
        if ($forbiddenSegments -contains $child.Name.ToLowerInvariant()) { continue }
        $stack.Push($child)
    }
}

# 2. Dossiers temporaires de la suite de tests (forme reconnue uniquement).
foreach ($dir in @(Get-ChildItem -LiteralPath $tempRoot -Directory -Force -Filter 'pdv_tests_*' -ErrorAction SilentlyContinue)) {
    $names = @(Get-ChildItem -LiteralPath $dir.FullName -Force -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    $unexpected = @($names | Where-Object { @('pipeline.yaml', 'original', 'sources', 'workspaces', 'runs', 'reports', 'cache') -notcontains $_ })
    if ($unexpected.Count -eq 0) { Add-Candidate 'temporaire de tests (pdv_tests_*)' $dir }
    else { Write-CleanLog "CONSERVÉ $($dir.FullName) : contenu non reconnu ($($unexpected -join ', '))" }
}

# 3. Répertoires temporaires de pytest de l'utilisateur courant.
$pytestTmp = Join-Path $tempRoot ("pytest-of-" + $env:USERNAME)
if (Test-Path -LiteralPath $pytestTmp) { Add-Candidate 'temporaire pytest' (Get-Item -LiteralPath $pytestTmp -Force) }

Write-CleanLog "Mode=$Mode IncludePipCache=$IncludePipCache Racine=$repoRoot Temp=$tempRoot"
$totalMB = 0.0
$rows = foreach ($c in $candidates) {
    $reason = Get-RefusalReason $c.Dir
    # pdv_tests_* contient un sous-dossier « workspaces » de test : il est autorisé à cet endroit précis.
    if ($reason -and $c.Category -like 'temporaire*' -and $reason -like 'chemin protégé*') { $reason = $null }
    $size = Get-DirSizeMB $c.Path
    if (-not $reason) { $totalMB += $size }
    [pscustomobject]@{ Catégorie = $c.Category; 'Taille (Mo)' = $size; Décision = $(if ($reason) { "CONSERVÉ : $reason" } else { 'supprimable' }); Chemin = $c.Path }
}

$pipInfo = $null
if ($IncludePipCache -and (Test-Path $script:HorizonPython)) {
    $pipDir = (Invoke-HorizonNativeQuiet $script:HorizonPython @('-m', 'pip', 'cache', 'dir')).Output | Select-Object -Last 1
    if ($pipDir -and (Test-Path -LiteralPath $pipDir)) {
        $pipInfo = [pscustomobject]@{ Path = $pipDir; SizeMB = (Get-DirSizeMB $pipDir) }
        $totalMB += $pipInfo.SizeMB
    }
}

$rows | Sort-Object Catégorie, Chemin | Format-Table -AutoSize -Wrap | Out-String -Width 220 | Write-Host
if ($pipInfo) { Write-Host ("Cache pip : {0:N1} Mo ({1})" -f $pipInfo.SizeMB, $pipInfo.Path) }
Write-Host ("Total récupérable estimé : {0:N1} Mo" -f $totalMB)
foreach ($r in $rows) { Write-CleanLog ("INVENTAIRE {0} | {1} Mo | {2} | {3}" -f $r.Catégorie, $r.'Taille (Mo)', $r.Décision, $r.Chemin) }

if ($Mode -eq 'Inventory') { Write-HorizonInfo "Inventaire seul : rien n'a été supprimé. Journal : $logPath"; exit 0 }

if ($Mode -eq 'Execute') {
    if ((Get-HorizonOwnedProcess 'api') -or (Get-HorizonOwnedProcess 'worker')) {
        Write-HorizonWarn 'Horizon est en cours d''exécution : arrêtez-le (horizon-stop.bat) avant le nettoyage.'
        Write-CleanLog 'REFUS : Horizon en cours d''exécution'
        exit 4
    }
}

$freed = 0.0
foreach ($r in $rows) {
    if ($r.Décision -ne 'supprimable') { continue }
    if ($Mode -eq 'DryRun') { Write-CleanLog "SIMULATION suppression $($r.Chemin)"; continue }
    # Revérification immédiate avant suppression (l'arborescence a pu changer depuis l'inventaire).
    $dir = Get-Item -LiteralPath $r.Chemin -Force -ErrorAction SilentlyContinue
    if ($null -eq $dir) { continue }
    $reason = Get-RefusalReason $dir
    if ($reason -and -not ($r.Catégorie -like 'temporaire*' -and $reason -like 'chemin protégé*')) {
        Write-CleanLog "REFUS au moment de supprimer $($r.Chemin) : $reason"; continue
    }
    try {
        Remove-Item -LiteralPath $r.Chemin -Recurse -Force -ErrorAction Stop
        $freed += $r.'Taille (Mo)'
        Write-CleanLog "SUPPRIMÉ $($r.Chemin) ($($r.'Taille (Mo)') Mo)"
    } catch {
        Write-CleanLog "ÉCHEC $($r.Chemin) : $($_.Exception.Message)"
    }
}

if ($pipInfo) {
    if ($Mode -eq 'DryRun') { Write-CleanLog "SIMULATION pip cache purge ($($pipInfo.SizeMB) Mo)" }
    else {
        $purge = Invoke-HorizonNativeQuiet $script:HorizonPython @('-m', 'pip', 'cache', 'purge')
        Write-CleanLog "pip cache purge : $($purge.Output -join ' ')"
        if ($purge.ExitCode -eq 0) { $freed += $pipInfo.SizeMB }
    }
}

if ($Mode -eq 'DryRun') { Write-HorizonInfo "Simulation terminée : rien n'a été supprimé. Journal : $logPath" }
else { Write-HorizonInfo ("Nettoyage terminé : {0:N1} Mo libérés. Journal : {1}" -f $freed, $logPath) }
exit 0
