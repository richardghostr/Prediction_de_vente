<#
.SYNOPSIS
  Nettoyage prudent des caches régénérables d'Horizon. Par défaut : inventaire seul, rien n'est supprimé.
.DESCRIPTION
  Modes :
    -Mode Inventory (défaut) : liste les candidats, leur taille et la décision.
    -Mode DryRun             : simule la suppression et journalise ce qui serait supprimé.
    -Mode Execute            : supprime, après les mêmes contrôles refaits juste avant chaque suppression.

  Principe : PREUVE D'APPARTENANCE OU REFUS. Un élément n'est supprimable que si son appartenance à
  Horizon est démontrée ; le nom seul ne suffit jamais. En cas de doute ou d'échec d'un contrôle du
  système de fichiers, l'élément est conservé et la raison journalisée.

  Candidats (liste stricte, rien d'autre) :
    1. Caches Python DANS le dépôt Horizon : __pycache__, .pytest_cache, .mypy_cache, .ruff_cache.
       Preuve : chemin réel sous la racine du dépôt (aucun lien ni jonction sur le trajet) et aucun
       fichier suivi par Git à l'intérieur.
    2. Dossiers temporaires HORS du dépôt (%TEMP%\pdv_tests_*, %TEMP%\horizon-qa-*).
       Preuve : marqueur de propriété .horizon-owner.json à leur racine, écrit par Horizon à leur
       création (owner = "horizon", project = "prediction-de-vente", kind connu). Sans marqueur valide :
       conservés, même si leur contenu ressemble à celui d'Horizon.
    3. Option explicite, partagée entre projets : -IncludePipCache (pip cache purge). Jamais par défaut.

  Jamais supprimés : %TEMP%\pytest-of-<utilisateur> (partagé entre tous les projets Python), venv,
  workspaces, data, models, reports, archive, .git, fichiers suivis par Git, bases SQLite (et -wal,
  -shm, -journal), fichiers .env, éléments contenant un lien symbolique ou une jonction, éléments dont
  l'inspection échoue. Aucune tâche planifiée n'est créée.
.PARAMETER RepoRoot
  Racine du dépôt (défaut : celle qui contient ce script). Sert aussi aux tests sur un dépôt synthétique.
.PARAMETER TempRoot
  Racine des temporaires (défaut : %TEMP%). Sert aux tests sur un dossier synthétique.
#>
param(
    [ValidateSet('Inventory', 'DryRun', 'Execute')]
    [string]$Mode = 'Inventory',
    [switch]$IncludePipCache,
    [string]$RepoRoot,
    [string]$TempRoot
)
. "$PSScriptRoot\..\windows\HorizonCommon.ps1"

$OwnerMarkerName = '.horizon-owner.json'
$OwnerProject = 'prediction-de-vente'
$OwnerKinds = @('pytest-session', 'qa-run')
$RepoCacheNames = @('__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache')
$TempPatterns = @('pdv_tests_*', 'horizon-qa-*')
# Interdits à tout niveau, et répertoires de données interdits à la racine du dépôt (src/data reste du code).
$ForbiddenAnywhere = @('.git', 'venv', '.venv', 'node_modules')
$ForbiddenTopLevel = @('workspaces', 'data', 'models', 'reports', 'archive')

function ConvertTo-RootPath([string]$Path) {
    return ([System.IO.Path]::GetFullPath($Path).TrimEnd('\') + '\')
}
$repoRootPath = ConvertTo-RootPath $(if ($RepoRoot) { $RepoRoot } else { $script:HorizonRoot })
$tempRootPath = ConvertTo-RootPath $(if ($TempRoot) { $TempRoot } else { [System.IO.Path]::GetTempPath() })

New-Item -ItemType Directory -Force -Path $script:HorizonLogDir | Out-Null
$logPath = Join-Path $script:HorizonLogDir ("clean-{0}-{1}-{2}.log" -f $Mode.ToLower(), (Get-Date -Format 'yyyyMMdd-HHmmss'), $PID)
function Write-CleanLog([string]$Message) {
    Add-Content -Path $logPath -Value ("{0} {1}" -f (Get-Date -Format 's'), $Message) -Encoding UTF8
}

function Test-ReparsePoint([System.IO.FileSystemInfo]$Item) {
    return [bool]($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

function Test-UnderRoot([string]$FullPath, [string]$Root) {
    $p = ConvertTo-RootPath $FullPath
    return ($p.StartsWith($Root, [System.StringComparison]::OrdinalIgnoreCase) -and $p.Length -gt $Root.Length)
}

# Vérifie qu'aucun dossier entre la racine (incluse) et l'élément (inclus) n'est un lien ou une jonction :
# le chemin réel est alors bien celui qui est inspecté.
function Get-PathLinkProblem([string]$FullPath, [string]$Root) {
    $current = [System.IO.Path]::GetFullPath($FullPath).TrimEnd('\')
    $stop = $Root.TrimEnd('\')
    while ($true) {
        $item = Get-Item -LiteralPath $current -Force -ErrorAction SilentlyContinue
        if ($null -eq $item) { return "chemin illisible ($current)" }
        if (Test-ReparsePoint $item) { return "lien ou jonction sur le chemin ($current)" }
        if ($current.Length -le $stop.Length) { break }
        $current = [System.IO.Path]::GetDirectoryName($current)
        if ($null -eq $current) { return 'racine introuvable' }
    }
    return $null
}

# Inspection complète du contenu. Toute erreur d'énumération = inspection impossible = refus.
function Get-ContentProblem([string]$FullPath) {
    $errs = $null
    $items = @(Get-ChildItem -LiteralPath $FullPath -Recurse -Force -ErrorAction SilentlyContinue -ErrorVariable errs)
    if ($errs -and $errs.Count -gt 0) { return "inspection impossible ($($errs[0].Exception.Message))" }
    foreach ($i in $items) {
        if (Test-ReparsePoint $i) { return "contient un lien ou une jonction ($($i.FullName))" }
        if (-not $i.PSIsContainer) {
            if ($i.Name -match '\.(sqlite|sqlite3|db)(-wal|-shm|-journal)?$') { return "contient une base SQLite ($($i.Name))" }
            if ($i.Name -like '.env*') { return "contient un fichier .env ($($i.Name))" }
        }
    }
    return $null
}

function Get-TrackedFileProblem([string]$FullPath) {
    $relative = (ConvertTo-RootPath $FullPath).Substring($repoRootPath.Length).TrimEnd('\')
    $git = Invoke-HorizonNativeQuiet 'git' @('-C', $repoRootPath.TrimEnd('\'), 'ls-files', '--', $relative)
    if ($git.ExitCode -ne 0) { return 'contrôle Git impossible' }
    if ($git.Output) { return "contient un fichier suivi par Git ($(@($git.Output)[0]))" }
    return $null
}

function Get-OwnerMarkerProblem([string]$FullPath) {
    $marker = Join-Path $FullPath $OwnerMarkerName
    $item = Get-Item -LiteralPath $marker -Force -ErrorAction SilentlyContinue
    if ($null -eq $item -or $item.PSIsContainer) { return 'aucune preuve d''appartenance (marqueur absent)' }
    if (Test-ReparsePoint $item) { return 'marqueur de propriété invalide (lien)' }
    try { $data = Get-Content -LiteralPath $marker -Raw -ErrorAction Stop | ConvertFrom-Json } catch { return 'marqueur de propriété illisible' }
    $names = @($data.PSObject.Properties.Name)
    foreach ($k in 'owner', 'project', 'kind') { if ($names -notcontains $k) { return "marqueur de propriété incomplet ($k)" } }
    if ($data.owner -ne 'horizon' -or $data.project -ne $OwnerProject) { return "appartient à un autre propriétaire ($($data.owner)/$($data.project))" }
    if ($OwnerKinds -notcontains $data.kind) { return "type d'artefact inconnu ($($data.kind))" }
    return $null
}

# Contrôle complet d'un candidat. Renvoie $null si la suppression est sûre, sinon la raison du refus.
function Get-RefusalReason([pscustomobject]$Candidate) {
    $path = $Candidate.Path
    try {
        if (-not (Test-Path -LiteralPath $path)) { return 'disparu' }
        if ($Candidate.Scope -eq 'repo') {
            if (-not (Test-UnderRoot $path $repoRootPath)) { return 'hors du dépôt' }
            $relative = (ConvertTo-RootPath $path).Substring($repoRootPath.Length).TrimEnd('\').Split('\')
            if ($RepoCacheNames -notcontains $relative[-1]) { return 'nom hors liste' }
            foreach ($segment in $relative) {
                if ($ForbiddenAnywhere -contains $segment.ToLowerInvariant()) { return "chemin protégé ($segment)" }
            }
            if ($ForbiddenTopLevel -contains $relative[0].ToLowerInvariant()) { return "chemin protégé ($($relative[0]))" }
            $problem = Get-PathLinkProblem $path $repoRootPath
            if ($problem) { return $problem }
            $problem = Get-ContentProblem $path
            if ($problem) { return $problem }
            return (Get-TrackedFileProblem $path)
        }
        if (-not (Test-UnderRoot $path $tempRootPath)) { return 'hors du répertoire temporaire' }
        $leaf = Split-Path $path -Leaf
        if ((ConvertTo-RootPath (Split-Path $path -Parent)) -ne $tempRootPath) { return 'pas directement sous le répertoire temporaire' }
        $matched = $false
        foreach ($pattern in $TempPatterns) { if ($leaf -like $pattern) { $matched = $true } }
        if (-not $matched) { return 'nom hors liste' }
        $problem = Get-PathLinkProblem $path $tempRootPath
        if ($problem) { return $problem }
        $problem = Get-OwnerMarkerProblem $path
        if ($problem) { return $problem }
        $problem = Get-ContentProblem $path
        if ($problem) { return $problem }
        if (Test-UnderRoot $path $repoRootPath) { return (Get-TrackedFileProblem $path) }
        return $null
    } catch {
        return "contrôle impossible ($($_.Exception.Message))"
    }
}

function Get-DirSizeMB([string]$Path) {
    [double]$sum = 0
    foreach ($file in @(Get-ChildItem -LiteralPath $Path -Recurse -Force -File -ErrorAction SilentlyContinue)) { $sum += $file.Length }
    return [math]::Round($sum / 1MB, 1)
}

# --- Recherche des candidats ---------------------------------------------------------------------
$candidates = New-Object System.Collections.Generic.List[object]
$stack = New-Object System.Collections.Generic.Stack[string]
$stack.Push($repoRootPath.TrimEnd('\'))
while ($stack.Count -gt 0) {
    $current = $stack.Pop()
    foreach ($child in @(Get-ChildItem -LiteralPath $current -Directory -Force -ErrorAction SilentlyContinue)) {
        if (Test-ReparsePoint $child) { continue }                       # ne jamais suivre un lien
        if ($RepoCacheNames -contains $child.Name) {
            $candidates.Add([pscustomobject]@{ Category = 'cache Python (dépôt)'; Scope = 'repo'; Path = $child.FullName })
            continue
        }
        if ($ForbiddenAnywhere -contains $child.Name.ToLowerInvariant()) { continue }
        if ($current -eq $repoRootPath.TrimEnd('\') -and $ForbiddenTopLevel -contains $child.Name.ToLowerInvariant()) { continue }
        $stack.Push($child.FullName)
    }
}
foreach ($pattern in $TempPatterns) {
    foreach ($dir in @(Get-ChildItem -LiteralPath $tempRootPath -Directory -Force -Filter $pattern -ErrorAction SilentlyContinue)) {
        $candidates.Add([pscustomobject]@{ Category = "temporaire ($pattern)"; Scope = 'temp'; Path = $dir.FullName })
    }
}

Write-CleanLog "Mode=$Mode IncludePipCache=$IncludePipCache Dépôt=$repoRootPath Temp=$tempRootPath"
Write-CleanLog "Jamais candidat : $(Join-Path $tempRootPath ('pytest-of-' + $env:USERNAME)) (partagé entre projets)"
$totalMB = 0.0
$rows = foreach ($c in $candidates) {
    $reason = Get-RefusalReason $c
    $size = Get-DirSizeMB $c.Path
    if (-not $reason) { $totalMB += $size }
    [pscustomobject]@{ Catégorie = $c.Category; 'Taille (Mo)' = $size
                       Décision = $(if ($reason) { "CONSERVÉ : $reason" } else { 'supprimable' })
                       Chemin = $c.Path; Candidate = $c }
}
$rows = @($rows)

$pipInfo = $null
if ($IncludePipCache -and (Test-Path $script:HorizonPython)) {
    $pipDir = (Invoke-HorizonNativeQuiet $script:HorizonPython @('-m', 'pip', 'cache', 'dir')).Output | Select-Object -Last 1
    if ($pipDir -and (Test-Path -LiteralPath $pipDir)) {
        $pipInfo = [pscustomobject]@{ Path = $pipDir; SizeMB = (Get-DirSizeMB $pipDir) }
        $totalMB += $pipInfo.SizeMB
    }
}

$rows | Sort-Object Catégorie, Chemin | Select-Object Catégorie, 'Taille (Mo)', Décision, Chemin |
    Format-Table -AutoSize -Wrap | Out-String -Width 220 | Write-Host
if ($pipInfo) { Write-Host ("Cache pip (option explicite, partagé entre projets) : {0:N1} Mo ({1})" -f $pipInfo.SizeMB, $pipInfo.Path) }
Write-Host ("Total récupérable estimé : {0:N1} Mo" -f $totalMB)
foreach ($r in $rows) { Write-CleanLog ("INVENTAIRE {0} | {1} Mo | {2} | {3}" -f $r.Catégorie, $r.'Taille (Mo)', $r.Décision, $r.Chemin) }

if ($Mode -eq 'Inventory') { Write-HorizonInfo "Inventaire seul : rien n'a été supprimé. Journal : $logPath"; exit 0 }

if ($Mode -eq 'Execute' -and ((Get-HorizonOwnedProcess 'api') -or (Get-HorizonOwnedProcess 'worker'))) {
    Write-HorizonWarn 'Horizon est en cours d''exécution : arrêtez-le (horizon-stop.bat) avant le nettoyage.'
    Write-CleanLog 'REFUS : Horizon en cours d''exécution'
    exit 4
}

$freed = 0.0
foreach ($r in $rows) {
    if ($r.Décision -ne 'supprimable') { continue }
    if ($Mode -eq 'DryRun') { Write-CleanLog "SIMULATION suppression $($r.Chemin)"; continue }
    # Revérification complète immédiatement avant la suppression.
    $reason = Get-RefusalReason $r.Candidate
    if ($reason) { Write-CleanLog "REFUS au moment de supprimer $($r.Chemin) : $reason"; continue }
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
