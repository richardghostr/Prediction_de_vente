[CmdletBinding()]
param(
    [string]$PythonPath,
    [string]$OutputRoot,
    [int]$StartupTimeoutSeconds = 300,
    [switch]$SkipHostSuite,
    [switch]$SelfTest
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$QaId = [Guid]::NewGuid().ToString("N")
$RunId = $QaId.Substring(0, 16)
$Project = "horizon-qa-$RunId"
$ImageTag = "qa-$RunId"
$StartedAt = Get-Date
if (-not $OutputRoot) { $OutputRoot = Join-Path ([System.IO.Path]::GetTempPath()) "Horizon-Module02-QA" }
$ReportDir = Join-Path $OutputRoot $QaId
$QaRoot = Join-Path $ReportDir "runtime"
$Records = New-Object System.Collections.Generic.List[object]
$Diagnostics = New-Object System.Collections.Generic.List[string]
$script:SecondaryFailures = New-Object System.Collections.Generic.List[string]
$script:SelfTestMode = [bool]$SelfTest
$script:SelfTestNativeInvoker = $null
$Failure = $null
$Blocked = $false
$ComposeStarted = $false
$script:Commit = ""
$script:ReportStatus = $null
$script:ReportStatusCode = $null
$script:ComposeReady = $false
$PythonExe = $null
$PythonVersion = $null
$Port = $null
$ComposeFile = Join-Path $Root "docker-compose.yml"
$OverrideFile = Join-Path $ReportDir "compose.qa.yml"
$EnvFile = Join-Path $ReportDir "compose.qa.env"
$Docker = Get-Command docker -ErrorAction SilentlyContinue

function Protect-Text([string]$Text) {
    if ($null -eq $Text) { return "" }
    $QuotedSecretPattern = '(?i)((?:["'']?)(?:password|passwd|secret|token|access[_-]?token|refresh[_-]?token|csrf(?:[_-]?token)?|authorization|cookie|set-cookie|api[_-]?key|github[_-]?token|gh[_-]?token)(?:["'']?)\s*[:=]\s*)(["''])(.*?)\2'
    $Value = [regex]::Replace($Text, $QuotedSecretPattern, '$1$2[REDACTED]$2')
    $Value = [regex]::Replace($Value, "(?i)((?:cookie|set-cookie|authorization|x-csrf-token|csrf(?:[_-]?token)?|password|passwd|secret|access[_-]?token|refresh[_-]?token|api[_-]?key|github[_-]?token)\s*[:=]\s*)([^\r\n,}]+)", '$1[REDACTED]')
    $Value = [regex]::Replace($Value, "(?i)(Bearer\s+)[A-Za-z0-9._~+/-]+=*", '$1[REDACTED]')
    $Value = [regex]::Replace($Value, "\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b", "[REDACTED_GITHUB_TOKEN]")
    $Value = [regex]::Replace($Value, "\bAKIA[0-9A-Z]{16}\b", "[REDACTED_AWS_ACCESS_KEY]")
    $Value = [regex]::Replace($Value, '(?i)(https?://[^:/\s]+:)([^@/\s]+)(@)', '$1[REDACTED]$3')
    return [regex]::Replace($Value, '\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b', '[REDACTED_JWT]')
}

function Get-QaImageRevision([string]$LabelsJson, [string]$LabelName = "org.opencontainers.image.revision") {
    try {
        $Labels = ConvertFrom-Json -InputObject $LabelsJson -ErrorAction Stop
        if ($null -eq $Labels) { return $null }
        $Property = $Labels.PSObject.Properties[$LabelName]
        if ($null -eq $Property -or $null -eq $Property.Value) { return $null }
        return [string]$Property.Value
    } catch { return $null }
}

function Measure-QaStorage([string]$Path, [scriptblock]$Enumerator = $null) {
    try {
        if (-not $Enumerator -and -not (Test-Path -LiteralPath $Path -PathType Container -ErrorAction Stop)) {
            return [PSCustomObject]@{ Bytes = 0L; Status = "PARTIEL"; Detail = "Directory absent or not initialized" }
        }
        if ($Enumerator) { $Files = @(& $Enumerator $Path) }
        else { $Files = @(Get-ChildItem -LiteralPath $Path -File -Recurse -ErrorAction Stop) }
        [long]$Bytes = 0
        foreach ($File in $Files) { $Bytes += [long]$File.Length }
        return [PSCustomObject]@{ Bytes = $Bytes; Status = "VALIDÉ"; Detail = "Accessible; $($Files.Count) file(s)" }
    } catch {
        return [PSCustomObject]@{ Bytes = $null; Status = "PARTIEL"; Detail = (Protect-Text ("Storage measurement unavailable: " + $_.Exception.GetType().Name)) }
    }
}

function Write-QaText([string]$Path, [string]$Content, [scriptblock]$Writer = $null) {
    try {
        $Parent = Split-Path -Parent $Path
        if ($Parent) { [void][System.IO.Directory]::CreateDirectory($Parent) }
        if ($Writer) { & $Writer $Path $Content }
        else { [System.IO.File]::WriteAllText($Path, $Content, ([System.Text.UTF8Encoding]::new($false))) }
        return [PSCustomObject]@{ Succeeded = $true; Error = $null }
    } catch {
        return [PSCustomObject]@{ Succeeded = $false; Error = (Protect-Text ($_.Exception.GetType().Name + ": " + $_.Exception.Message)) }
    }
}

function Add-QaFinalizationFailure([string]$Stage, [string]$Message) {
    $SafeMessage = Protect-Text $Message
    $script:SecondaryFailures.Add(("$Stage failed: $SafeMessage"))
    if (-not $script:Failure) { $script:Failure = "QA finalization failed during ${Stage}: $SafeMessage" }
}

function Invoke-QaFinallyAction([string]$Stage, [scriptblock]$Action) {
    try {
        $Value = & $Action
        return [PSCustomObject]@{ Succeeded = $true; Value = $Value }
    } catch {
        Add-QaFinalizationFailure $Stage ($_.Exception.GetType().Name + ": " + $_.Exception.Message)
        return [PSCustomObject]@{ Succeeded = $false; Value = $null }
    }
}

function ConvertTo-QaStatusCode([string]$Status) {
    switch -CaseSensitive ($Status) {
        "VALIDÉ" { return "PASS" }
        "ÉCHEC" { return "FAIL" }
        "PARTIEL" { return "PARTIAL" }
        "NON EXÉCUTÉ" { return "NOT_RUN" }
        "BLOQUÉ" { return "BLOCKED" }
        default { throw "Invalid report status: $Status" }
    }
}

function ConvertFrom-QaStatusCode([string]$StatusCode) {
    switch -CaseSensitive ($StatusCode) {
        "PASS" { return "VALIDÉ" }
        "FAIL" { return "ÉCHEC" }
        "PARTIAL" { return "PARTIEL" }
        "NOT_RUN" { return "NON EXÉCUTÉ" }
        "BLOCKED" { return "BLOQUÉ" }
        default { throw "Invalid report status code: $StatusCode" }
    }
}

function Get-QaExitCode([string]$Failure, [bool]$Blocked, [string]$StatusCode) {
    if ($Failure) { if ($Blocked) { return 2 }; return 1 }
    if ($StatusCode -eq "FAIL") { return 1 }
    if ($StatusCode -in @("PARTIAL", "BLOCKED")) { return 2 }
    return 0
}

function Get-DockerExecArguments([string]$ContainerId, [string[]]$Command) {
    if ([string]::IsNullOrWhiteSpace($ContainerId)) { throw "docker exec requires a resolved container ID." }
    if ($null -eq $Command -or $Command.Count -eq 0) { throw "docker exec requires a container command." }
    if ($Command -contains "-T") { throw "docker exec does not support Compose exec's -T option." }
    return @("exec", $ContainerId) + $Command
}

function ConvertTo-NativeArgument([string]$Value) {
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') { return $Value }
    $Builder = New-Object System.Text.StringBuilder
    [void]$Builder.Append('"')
    $Backslashes = 0
    foreach ($Character in $Value.ToCharArray()) {
        if ($Character -eq '\') { $Backslashes++; continue }
        if ($Character -eq '"') {
            [void]$Builder.Append(('\' * (2 * $Backslashes + 1)))
            [void]$Builder.Append('"')
            $Backslashes = 0
            continue
        }
        if ($Backslashes -gt 0) { [void]$Builder.Append(('\' * $Backslashes)); $Backslashes = 0 }
        [void]$Builder.Append($Character)
    }
    if ($Backslashes -gt 0) { [void]$Builder.Append(('\' * (2 * $Backslashes)) ) }
    [void]$Builder.Append('"')
    return $Builder.ToString()
}

function Invoke-Native([string]$File, [string[]]$Arguments, [hashtable]$Environment = @{}, [int]$TimeoutSeconds = 120) {
    if ($script:SelfTestMode -and $null -ne $script:SelfTestNativeInvoker) {
        return & $script:SelfTestNativeInvoker $File $Arguments $Environment $TimeoutSeconds
    }
    $Info = New-Object System.Diagnostics.ProcessStartInfo
    $Info.FileName = $File
    $Info.Arguments = (($Arguments | ForEach-Object { ConvertTo-NativeArgument ([string]$_) }) -join ' ')
    $Info.WorkingDirectory = $Root
    $Info.UseShellExecute = $false
    $Info.CreateNoWindow = $true
    $Info.RedirectStandardOutput = $true
    $Info.RedirectStandardError = $true
    $Info.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $Info.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $Inherited = @($Info.EnvironmentVariables.Keys)
    foreach ($Name in $Inherited) {
        if ($Name -match '^(?i:HORIZON_)|^(?i:WORKSPACES_DIR|MODELS_DIR|REPORTS_DIR|PIPELINE_CONFIG|DATA_DIR|PYTHONPATH|PYTHONHOME|TMPDIR)$|^(?i:COMPOSE_)') {
            [void]$Info.EnvironmentVariables.Remove($Name)
        }
    }
    $Info.EnvironmentVariables["PYTHONUTF8"] = "1"
    $Info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8"
    foreach ($Name in $Environment.Keys) { $Info.EnvironmentVariables[[string]$Name] = [string]$Environment[$Name] }

    $Process = New-Object System.Diagnostics.Process
    $Process.StartInfo = $Info
    $Clock = [System.Diagnostics.Stopwatch]::StartNew()
    if (-not $Process.Start()) { throw "Could not start $File." }
    $StdoutTask = $Process.StandardOutput.ReadToEndAsync()
    $StderrTask = $Process.StandardError.ReadToEndAsync()
    $Exited = $Process.WaitForExit($TimeoutSeconds * 1000)
    if (-not $Exited) {
        try { $Process.Kill() } catch { }
        $Process.WaitForExit()
        $Clock.Stop()
        return [PSCustomObject]@{ ExitCode = 124; TimedOut = $true; Duration = [math]::Round($Clock.Elapsed.TotalSeconds, 3); Stdout = (Protect-Text $StdoutTask.Result); Stderr = (Protect-Text $StderrTask.Result); Command = (Protect-Text ($File + ' ' + $Info.Arguments)) }
    }
    $Process.WaitForExit()
    $Clock.Stop()
    return [PSCustomObject]@{ ExitCode = $Process.ExitCode; TimedOut = $false; Duration = [math]::Round($Clock.Elapsed.TotalSeconds, 3); Stdout = (Protect-Text $StdoutTask.Result); Stderr = (Protect-Text $StderrTask.Result); Command = (Protect-Text ($File + ' ' + $Info.Arguments)) }
}

function Add-Record([string]$Id, [string]$Objective, [string]$Command, [double]$Duration, [string]$Expected, [string]$Actual, [object]$ExitCode, [string]$Evidence, [string]$Status) {
    $StatusCode = ConvertTo-QaStatusCode $Status
    $Records.Add([PSCustomObject]@{
        id = $Id; objective = $Objective; command = (Protect-Text $Command); duration_seconds = $Duration
        expected = (Protect-Text $Expected); actual = (Protect-Text $Actual); exit_code = $ExitCode
        evidence = (Protect-Text $Evidence); status = $Status; status_code = $StatusCode
    })
}

function Invoke-Step([string]$Id, [string]$Objective, [string]$File, [string[]]$Arguments, [hashtable]$Environment = @{}, [int]$TimeoutSeconds = 120, [string]$Expected = "Exit code 0", [switch]$AllowFailure) {
    $Result = Invoke-Native $File $Arguments $Environment $TimeoutSeconds
    $Output = ($Result.Stdout + "`n" + $Result.Stderr).Trim()
    if ($Output.Length -gt 3000) { $Output = $Output.Substring(0, 3000) + "`n[output truncated]" }
    $Status = if ($Result.ExitCode -eq 0) { "VALIDÉ" } else { "ÉCHEC" }
    Add-Record $Id $Objective $Result.Command $Result.Duration $Expected $(if ($Result.ExitCode -eq 0) { "Command completed" } else { "Command failed or timed out" }) $Result.ExitCode $Output $Status
    if ($Result.ExitCode -ne 0) {
        $RawSanitizedOutput = Protect-Text ($Result.Stdout + "`n" + $Result.Stderr)
        if ($RawSanitizedOutput.Length -gt 100000) { $RawSanitizedOutput = $RawSanitizedOutput.Substring(0, 100000) + "`n[diagnostic truncated after redaction]" }
        $Diagnostics.Add(("## failed command: " + $Result.Command + "`n" + $RawSanitizedOutput))
    }
    if ($Result.ExitCode -ne 0 -and -not $AllowFailure) { throw "QA step $Id failed (exit code $($Result.ExitCode)); see the sanitized report." }
    return $Result
}

function Find-Python {
    $Candidates = New-Object System.Collections.Generic.List[object]
    if ($PythonPath) { $Candidates.Add([PSCustomObject]@{ File = $PythonPath; Args = @() }) }
    $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($PyLauncher) {
        foreach ($Version in @("3.11", "3.14")) { $Candidates.Add([PSCustomObject]@{ File = $PyLauncher.Source; Args = @("-$Version") }) }
    }
    $Python311 = Get-Command "python3.11" -ErrorAction SilentlyContinue
    if ($Python311) { $Candidates.Add([PSCustomObject]@{ File = $Python311.Source; Args = @() }) }
    $RepoVenv = Join-Path $Root ".venv\Scripts\python.exe"
    if (Test-Path $RepoVenv) { $Candidates.Add([PSCustomObject]@{ File = $RepoVenv; Args = @() }) }
    foreach ($Name in @("python3", "python")) {
        $Found = Get-Command $Name -ErrorAction SilentlyContinue
        if ($Found) { $Candidates.Add([PSCustomObject]@{ File = $Found.Source; Args = @() }) }
    }
    foreach ($Candidate in $Candidates) {
        try {
            $Probe = Invoke-Native $Candidate.File ($Candidate.Args + @("-c", "import sys; print(sys.executable); print('%d.%d.%d' % sys.version_info[:3])")) @{} 15
            if ($Probe.ExitCode -eq 0) {
                $Lines = @($Probe.Stdout -split "`r?`n" | Where-Object { $_.Trim() })
                if ($Lines.Count -ge 2 -and $Lines[$Lines.Count - 1].Trim() -match '^3\.(1[1-9]|[2-9][0-9])\.') { return [PSCustomObject]@{ File = $Candidate.File; Prefix = $Candidate.Args; Executable = $Lines[$Lines.Count - 2].Trim(); Version = $Lines[$Lines.Count - 1].Trim() } }
            }
        } catch { }
    }
    return $null
}

function Get-AvailablePort {
    $Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    try { $Listener.Start(); return [int]$Listener.LocalEndpoint.Port }
    finally { $Listener.Stop() }
}

function Get-ComposeArgs([string[]]$Tail) {
    return @("compose", "--env-file", $EnvFile, "--project-name", $Project, "--profile", "training", "-f", $ComposeFile, "-f", $OverrideFile) + $Tail
}

function Save-Reports {
    $JsonPath = Join-Path $ReportDir "rapport.json"
    $MarkdownPath = Join-Path $ReportDir "rapport.md"
    $DiagnosticsPath = Join-Path $ReportDir "diagnostics-redacted.txt"
    $DiagnosticsWrite = Write-QaText $DiagnosticsPath ($Diagnostics -join "`n`n")
    if (-not $DiagnosticsWrite.Succeeded) { Add-QaFinalizationFailure "diagnostics report" $DiagnosticsWrite.Error }
    $StatusCodes = @($Records | ForEach-Object { $_.status_code })
    if ($Failure) { $StatusCode = if ($Blocked) { "BLOCKED" } else { "FAIL" } }
    elseif ($StatusCodes -contains "FAIL") { $StatusCode = "FAIL" }
    elseif ($StatusCodes -contains "BLOCKED") { $StatusCode = "BLOCKED" }
    elseif ($StatusCodes -contains "PARTIAL" -or $StatusCodes -contains "NOT_RUN") { $StatusCode = "PARTIAL" }
    else { $StatusCode = "PASS" }
    $StatusLabel = ConvertFrom-QaStatusCode $StatusCode
    $Summary = [PSCustomObject]@{
        qa_id = $QaId; project = $Project; image_tag = "horizon-runtime:$ImageTag"; git_commit = $script:Commit
        python = $PythonVersion; port = $Port; started_at = $StartedAt.ToString("o"); finished_at = (Get-Date).ToString("o")
        status = $StatusLabel; status_code = $StatusCode
        failure = (Protect-Text $Failure); secondary_failures = @($script:SecondaryFailures.ToArray())
        results = @($Records.ToArray()); diagnostics_file = "diagnostics-redacted.txt"
    }
    $script:ReportStatus = $Summary.status
    $script:ReportStatusCode = $Summary.status_code
    $JsonWrite = Write-QaText $JsonPath ($Summary | ConvertTo-Json -Depth 12)
    if (-not $JsonWrite.Succeeded) { Add-QaFinalizationFailure "JSON report" $JsonWrite.Error }
    if ($Failure) {
        $Summary.status_code = if ($Blocked) { "BLOCKED" } else { "FAIL" }
        $Summary.status = ConvertFrom-QaStatusCode $Summary.status_code
        $Summary.failure = Protect-Text $Failure
        $Summary.secondary_failures = @($script:SecondaryFailures.ToArray())
        $script:ReportStatus = $Summary.status
        $script:ReportStatusCode = $Summary.status_code
    }
    $Lines = New-Object System.Collections.Generic.List[string]
    $Lines.Add("# Horizon Module 02 QA")
    $Lines.Add("")
    $Lines.Add("- Run: ``$QaId``")
    $Lines.Add("- Commit: ``$($script:Commit)``")
    $Lines.Add("- Image: ``horizon-runtime:$ImageTag``")
    $Lines.Add("- Python: ``$PythonVersion``")
    $Lines.Add("- Status: **$($Summary.status)** — code: $($Summary.status_code)")
    if ($Failure) { $Lines.Add("- Blocage/échec: $(Protect-Text $Failure)") }
    $Lines.Add("")
    $Lines.Add("| ID | Objectif | Commande | Durée (s) | Attendu | Obtenu | Code | Statut | Preuve |")
    $Lines.Add("|---|---|---|---:|---|---|---:|---|---|")
    foreach ($Item in $Records) {
        $Cells = @($Item.id, $Item.objective, $Item.command, $Item.duration_seconds, $Item.expected, $Item.actual, $Item.exit_code, $Item.status, $Item.evidence)
        $SafeCells = foreach ($Cell in $Cells) { ([string](Protect-Text ([string]$Cell)) -replace '\|', '\|' -replace "`r?`n", '<br>') }
        $Lines.Add("| " + ($SafeCells -join " | ") + " |")
    }
    $Lines.Add("")
    $Lines.Add("Les journaux et inspections ont été filtrés des champs de secrets avant écriture. Les journaux bruts ne sont pas conservés.")
    $MarkdownWrite = Write-QaText $MarkdownPath ($Lines -join "`n")
    if (-not $MarkdownWrite.Succeeded) {
        Add-QaFinalizationFailure "Markdown report" $MarkdownWrite.Error
        $Summary.status_code = if ($Blocked) { "BLOCKED" } else { "FAIL" }
        $Summary.status = ConvertFrom-QaStatusCode $Summary.status_code
        $Summary.failure = Protect-Text $Failure
        $Summary.secondary_failures = @($script:SecondaryFailures.ToArray())
        $script:ReportStatus = $Summary.status
        $script:ReportStatusCode = $Summary.status_code
        $JsonRefresh = Write-QaText $JsonPath ($Summary | ConvertTo-Json -Depth 12)
        if (-not $JsonRefresh.Succeeded) { Add-QaFinalizationFailure "JSON report refresh" $JsonRefresh.Error }
    }
    return [PSCustomObject]@{ Json = $JsonPath; Markdown = $MarkdownPath; Diagnostics = $DiagnosticsPath }
}

function Save-Diagnostics([string]$Text) {
    $Diagnostics.Add((Protect-Text $Text))
    $Path = Join-Path $ReportDir "diagnostics-redacted.txt"
    $Write = Write-QaText $Path ($Diagnostics -join "`n`n")
    if (-not $Write.Succeeded) { Add-QaFinalizationFailure "diagnostics report" $Write.Error }
}

function Collect-ComposeDiagnostics {
    if (-not $script:ComposeReady) { return }
    foreach ($Item in @(
        @{ Name = "compose ps -a"; Args = (Get-ComposeArgs @("ps", "-a")) },
        @{ Name = "compose logs"; Args = (Get-ComposeArgs @("logs", "--no-color", "--tail", "150", "app", "training-worker")) },
        @{ Name = "docker compose stats"; Args = (Get-ComposeArgs @("stats", "--no-stream")) }
    )) {
        try {
            $Output = Invoke-Native "docker" $Item.Args @{} 60
            Save-Diagnostics ("## " + $Item.Name + "`n" + $Output.Stdout + "`n" + $Output.Stderr)
        } catch { Save-Diagnostics ("## " + $Item.Name + "`nDiagnostic command failed: " + $_.Exception.Message) }
    }
    try {
        $Ids = Invoke-Native "docker" (Get-ComposeArgs @("ps", "-q", "app", "training-worker")) @{} 30
        if ($Ids.ExitCode -eq 0) {
            foreach ($ContainerId in @($Ids.Stdout -split "\s+" | Where-Object { $_ })) {
                $Inspect = Invoke-Native "docker" @("inspect", "--format", "{{json .State}} {{json .HostConfig.Memory}} {{json .HostConfig.PidsLimit}} {{json .HostConfig.ReadonlyRootfs}} {{json .HostConfig.CapDrop}} {{json .HostConfig.SecurityOpt}} {{json .HostConfig.Tmpfs}} {{json .Config.User}}", $ContainerId) @{} 30
                Save-Diagnostics ("## container-inspect $ContainerId`n" + $Inspect.Stdout + $Inspect.Stderr)
            }
        }
    } catch { Save-Diagnostics ("## container-inspect`nDiagnostic command failed: " + $_.Exception.Message) }
}

function Assert-QaSelfTest([bool]$Condition, [string]$Name) {
    if (-not $Condition) { throw "Self-test failed: $Name" }
    $script:SelfTestCount = $script:SelfTestCount + 1
}

function Invoke-QaSelfTests {
    $script:SelfTestCount = 0
    $TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("Horizon-QA-selftest-" + [Guid]::NewGuid().ToString("N"))
    [void][System.IO.Directory]::CreateDirectory($TempRoot)
    try {
        $ValidSha = "a" * 40
        Assert-QaSelfTest ((Get-QaImageRevision ('{"org.opencontainers.image.revision":"' + $ValidSha + '"}')) -eq $ValidSha) "valid dotted OCI label"
        Assert-QaSelfTest ($null -eq (Get-QaImageRevision '{"other":"value"}')) "missing OCI label"
        $WrongRevision = Get-QaImageRevision '{"org.opencontainers.image.revision":"wrong"}'
        Assert-QaSelfTest ($WrongRevision -eq "wrong" -and $WrongRevision -ne $ValidSha) "incorrect OCI label fails the full-SHA comparison"
        Assert-QaSelfTest ($null -eq (Get-QaImageRevision 'not-json')) "invalid label JSON fails closed"

        $EmptyPath = Join-Path $TempRoot "empty"
        [void][System.IO.Directory]::CreateDirectory($EmptyPath)
        $EmptyMeasure = Measure-QaStorage $EmptyPath
        Assert-QaSelfTest ($EmptyMeasure.Status -eq "VALIDÉ" -and $EmptyMeasure.Bytes -eq 0) "empty directory has zero size"
        $MissingMeasure = Measure-QaStorage (Join-Path $TempRoot "missing")
        Assert-QaSelfTest ($MissingMeasure.Status -eq "PARTIEL") "missing directory is classified"
        $InaccessibleMeasure = Measure-QaStorage $EmptyPath { param($Path) throw "simulated access denied" }
        Assert-QaSelfTest ($InaccessibleMeasure.Status -eq "PARTIEL" -and $null -eq $InaccessibleMeasure.Bytes) "inaccessible directory is handled"

        $FailedWrite = Write-QaText (Join-Path $TempRoot "simulated.txt") "test" { param($Path, $Text) throw "simulated write failure" }
        Assert-QaSelfTest (-not $FailedWrite.Succeeded) "report writer failure is contained"
        Assert-QaSelfTest ((Get-QaExitCode $null $false "PASS") -eq 0) "successful exit code"
        Assert-QaSelfTest ((Get-QaExitCode "failed" $false "FAIL") -eq 1) "failed exit code"
        Assert-QaSelfTest ((Get-QaExitCode "blocked" $true "BLOCKED") -eq 2) "blocked exit code"
        Assert-QaSelfTest ((Get-QaExitCode $null $false "PARTIAL") -eq 2) "partial exit code"
        Assert-QaSelfTest ((ConvertTo-QaStatusCode "ÉCHEC") -eq "FAIL" -and (ConvertFrom-QaStatusCode "NOT_RUN") -eq "NON EXÉCUTÉ") "localized labels map to language-independent codes"

        $RuntimePython = "import json; print({'persistent_queue': True})"
        $DockerExecArgs = Get-DockerExecArguments "container-123" @("python", "-c", $RuntimePython)
        $ExpectedDockerExecArgs = @("exec", "container-123", "python", "-c", $RuntimePython)
        Assert-QaSelfTest (([string]::Join([char]0, $DockerExecArgs) -ceq [string]::Join([char]0, $ExpectedDockerExecArgs)) -and $DockerExecArgs -notcontains "-T") "docker exec receives exact argv without Compose-only -T"
        $RejectedComposeFlag = $false
        try { Get-DockerExecArguments "container-123" @("-T", "python") | Out-Null } catch { $RejectedComposeFlag = $true }
        Assert-QaSelfTest $RejectedComposeFlag "docker exec rejects the Compose-only -T flag"
        $ScriptSource = [System.IO.File]::ReadAllText($PSCommandPath, [System.Text.Encoding]::UTF8)
        Assert-QaSelfTest ($ScriptSource -notmatch '@\("exec",\s*"-T"') "QA script contains no unsupported direct exec flag"
        Assert-QaSelfTest ((ConvertTo-NativeArgument "python -c 'print(1)'" ) -ceq "`"python -c 'print(1)'`"") "Windows native argument quoting preserves Python code"
        Assert-QaSelfTest ((ConvertTo-NativeArgument "C:\QA folder\") -ceq "`"C:\QA folder\\`"") "Windows native argument quoting escapes trailing backslashes"

        $script:ReportDir = $TempRoot
        $script:Failure = $null
        $Records.Clear()
        $Diagnostics.Clear()
        $script:SelfTestNativeInvoker = {
            param($File, $Arguments, $Environment, $TimeoutSeconds)
            [PSCustomObject]@{ ExitCode = $script:SelfTestExitCode; TimedOut = $false; Duration = 0.01; Stdout = ""; Stderr = ""; Command = "$File $($Arguments -join ' ')" }
        }
        foreach ($Stage in @(
            @{ Id = "SELFTEST-BUILD"; Name = "simulated Docker build" },
            @{ Id = "SELFTEST-START"; Name = "simulated service start" }
        )) {
            $script:SelfTestExitCode = 1
            try { Invoke-Step $Stage.Id $Stage.Name "docker" @("simulated") @{} 1 "simulated success" | Out-Null } catch { }
            $Record = @($Records | Where-Object { $_.id -eq $Stage.Id })[-1]
            Assert-QaSelfTest ($Record.status -eq "ÉCHEC" -and $Record.exit_code -eq 1) ($Stage.Name + " is recorded")
        }
        $script:SelfTestExitCode = 0
        $SuccessResult = Invoke-Step "SELFTEST-OK" "simulated successful step" "docker" @("simulated") @{} 1 "simulated success"
        Assert-QaSelfTest ($SuccessResult.ExitCode -eq 0) "successful command is surfaced"
        $script:SelfTestExitCode = 2
        $CodeTwoResult = Invoke-Step "SELFTEST-2" "simulated partial step" "docker" @("simulated") @{} 1 "simulated result" -AllowFailure
        Assert-QaSelfTest ($CodeTwoResult.ExitCode -eq 2) "native exit code 2 is preserved"
        $script:Failure = "simulated build failure"
        $FailedReports = Save-Reports
        $FailedJson = [System.IO.File]::ReadAllText($FailedReports.Json, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
        Assert-QaSelfTest ((Test-Path $FailedReports.Markdown) -and (Test-Path $FailedReports.Json) -and (Test-Path $FailedReports.Diagnostics)) "reports are persisted after simulated build/start failures"
        Assert-QaSelfTest ($FailedJson.status -eq "ÉCHEC" -and $FailedJson.status_code -eq "FAIL") "failure report retains a localized label and stable failure code"

        $script:Failure = "original build failure"
        $script:SecondaryFailures.Clear()
        [void](Invoke-QaFinallyAction "diagnostic collection" { throw "diagnostic unavailable" })
        [void](Invoke-QaFinallyAction "cleanup" { throw "cleanup unavailable" })
        Assert-QaSelfTest ($script:Failure -eq "original build failure") "diagnostics and cleanup preserve primary failure"
        Assert-QaSelfTest ($script:SecondaryFailures.Count -eq 2) "secondary finalization failures are retained"

        $script:Failure = $null
        $script:SecondaryFailures.Clear()
        $Records.Clear()
        $Diagnostics.Clear()
        $script:ReportDir = $TempRoot
        $script:QaId = "selftest"
        $script:Project = "horizon-qa-selftest"
        $script:ImageTag = "qa-selftest"
        $script:Commit = $ValidSha
        $script:PythonVersion = "3.11.0"
        $script:Port = 54321
        $script:StartedAt = Get-Date
        Add-Record "SELFTEST-UTF8" "Accès QA — Supérette" "synthetic accented text" 0 "libellé UTF-8" "données conservées" 0 "PowerShell 5.1 and 7 report encoding regression" "VALIDÉ"
        $Saved = Save-Reports
        Assert-QaSelfTest ((Test-Path $Saved.Markdown) -and (Test-Path $Saved.Json) -and (Test-Path $Saved.Diagnostics)) "all reports are produced when storage is available"
        $MarkdownText = [System.IO.File]::ReadAllText($Saved.Markdown, [System.Text.Encoding]::UTF8)
        $SuccessJson = [System.IO.File]::ReadAllText($Saved.Json, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
        $Utf8Record = @($SuccessJson.results | Where-Object { $_.id -eq "SELFTEST-UTF8" })[0]
        Assert-QaSelfTest ($MarkdownText.Contains("Accès QA — Supérette") -and $MarkdownText.Contains("VALIDÉ")) "Markdown report retains accented French text"
        Assert-QaSelfTest ($Utf8Record.objective -eq "Accès QA — Supérette" -and $Utf8Record.status_code -eq "PASS" -and $SuccessJson.status_code -eq "PASS") "JSON report retains accented text and stable status codes"
        return $script:SelfTestCount
    } finally {
        $script:SelfTestNativeInvoker = $null
        $script:SelfTestMode = $false
        if (Test-Path -LiteralPath $TempRoot) { Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

if ($SelfTest) {
    try {
        $SelfTestCount = Invoke-QaSelfTests
        Write-Output "PowerShell version: $($PSVersionTable.PSVersion)"
        Write-Output "PowerShell QA self-tests passed: $SelfTestCount"
        exit 0
    } catch {
        [System.Console]::Error.WriteLine((Protect-Text ($_.Exception.GetType().Name + ": " + $_.Exception.Message)))
        exit 1
    }
}

try {
    $ResolvedRoot = [System.IO.Path]::GetFullPath($Root).TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
    $ResolvedReportDir = [System.IO.Path]::GetFullPath($ReportDir).TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
    if ($ResolvedReportDir.StartsWith($ResolvedRoot, [System.StringComparison]::OrdinalIgnoreCase) -or $ResolvedRoot.StartsWith($ResolvedReportDir, [System.StringComparison]::OrdinalIgnoreCase)) {
        $Blocked = $true
        $Failure = "QA output must be outside the repository to avoid bind-mounting project data."
        $ReportDir = Join-Path ([System.IO.Path]::GetTempPath()) ("Horizon-Module02-QA-fallback-" + $QaId)
        $QaRoot = Join-Path $ReportDir "runtime"
        $OverrideFile = Join-Path $ReportDir "compose.qa.yml"
        $EnvFile = Join-Path $ReportDir "compose.qa.env"
        throw $Failure
    }
    New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $QaRoot "models") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $QaRoot "reports") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $QaRoot "workspaces") -Force | Out-Null
    $script:Commit = (git -C $Root rev-parse HEAD 2>$null).Trim()
    if ($LASTEXITCODE -ne 0 -or $script:Commit -notmatch '^[0-9a-fA-F]{40}$') { $Blocked = $true; throw "A full Git commit SHA is required for the OCI revision label." }
    $GitChanges = git -C $Root status --porcelain
    if ($LASTEXITCODE -ne 0 -or $GitChanges) { $Blocked = $true; throw "A clean worktree is required so the OCI full SHA identifies the exact build source." }
    Add-Record "GIT-01" "Identify full source revision" "git rev-parse HEAD; git status --porcelain" 0 "Full 40-hex SHA and clean source tree" $script:Commit 0 "Recorded as OCI revision and report metadata" "VALIDÉ"

    if (-not $Docker) { $Blocked = $true; Add-Record "DOCKER-01" "Docker CLI prerequisite" "Get-Command docker" 0 "Docker CLI available" "Docker CLI not found" $null "No Docker invocation" "BLOQUÉ"; throw "Docker CLI is not installed." }
    $DockerInfo = Invoke-Step "DOCKER-01" "Verify Docker Engine" "docker" @("info", "--format", "{{.ServerVersion}}") @{} 30 "Docker daemon responds" -AllowFailure
    if ($DockerInfo.ExitCode -ne 0) { $Blocked = $true; throw "Docker daemon is unavailable; no QA container was started." }
    $ComposeVersion = Invoke-Step "DOCKER-02" "Verify Docker Compose v2" "docker" @("compose", "version", "--short") @{} 30 "Docker Compose v2 available" -AllowFailure
    if ($ComposeVersion.ExitCode -ne 0) { $Blocked = $true; throw "Docker Compose v2 is unavailable; no QA container was started." }

    $ResolvedPython = Find-Python
    if (-not $ResolvedPython) { $Blocked = $true; Add-Record "PY-01" "Resolve Python interpreter" "Python launcher discovery" 0 "Python 3.11 or newer" "No working interpreter" $null "No global installation attempted" "BLOQUÉ"; throw "No usable Python interpreter was found." }
    $PythonExe = $ResolvedPython.Executable
    $PythonVersion = $ResolvedPython.Version
    $VersionParts = $PythonVersion.Split('.')
    if ([int]$VersionParts[0] -ne 3 -or [int]$VersionParts[1] -lt 11) { $Blocked = $true; throw "Python 3.11 or newer is required; found $PythonVersion." }
    $VenvDir = Join-Path $ReportDir "venv"
    Invoke-Step "PY-02" "Create isolated QA virtual environment" $PythonExe @("-m", "venv", $VenvDir) @{} 120 "Virtual environment created under the QA report directory"
    $PythonExe = Join-Path $VenvDir "Scripts\python.exe"
    $PipInstall = Invoke-Step "PY-03" "Install locked runtime and test dependencies in isolated venv" $PythonExe @("-m", "pip", "install", "--disable-pip-version-check", "-r", (Join-Path $Root "requirements.lock"), "-r", (Join-Path $Root "requirements-dev.txt")) @{} 1800 "All runtime versions from requirements.lock and test tools installed; global Python unchanged"
    Add-Record "PY-04" "Record Python environment support level" "python --version" 0 "Python 3.11 officially supported; 3.14 experimental; other 3.11+ versions exploratory" "Python $PythonVersion" 0 "Same pinned runtime lock; non-3.11 environments do not establish official support" $(if ($PythonVersion -like "3.11.*") { "VALIDÉ" } else { "PARTIEL" })

    $Port = Get-AvailablePort
    $QaRootCompose = $QaRoot.Replace('\', '/')
    $Override = @"
services:
  app:
    volumes:
      - type: bind
        source: "$QaRootCompose/models"
        target: /app/models
        bind:
          create_host_path: false
      - type: bind
        source: "$QaRootCompose/reports"
        target: /app/reports
        bind:
          create_host_path: false
      - type: bind
        source: "$QaRootCompose/workspaces"
        target: /app/workspaces
        bind:
          create_host_path: false
  training-worker:
    volumes:
      - type: bind
        source: "$QaRootCompose/models"
        target: /app/models
        bind:
          create_host_path: false
      - type: bind
        source: "$QaRootCompose/reports"
        target: /app/reports
        bind:
          create_host_path: false
      - type: bind
        source: "$QaRootCompose/workspaces"
        target: /app/workspaces
        bind:
          create_host_path: false
"@
    [System.IO.File]::WriteAllText($OverrideFile, $Override, ([System.Text.UTF8Encoding]::new($false)))
    $ComposeEnvLines = @(
        "HORIZON_BUILD_ID=$script:Commit", "HORIZON_IMAGE_TAG=$ImageTag", "HORIZON_API_PORT=$Port",
        "HORIZON_PERSISTENT_QUEUE=1", "HORIZON_ENV=development", "HORIZON_COOKIE_SECURE=0",
        "HORIZON_ALLOWED_HOSTS=localhost,127.0.0.1", "HORIZON_ENFORCE_TRAINING_CONTEXT=1",
        "HORIZON_MAX_WORKERS=1", "HORIZON_MAX_QUEUE_LENGTH=100", "HORIZON_NUMERIC_THREADS=1",
        "HORIZON_MAX_LOG_BYTES=2097152", "HORIZON_JOB_HISTORY_LIMIT=100", "HORIZON_QUEUE_HISTORY_LIMIT=5000",
        "HORIZON_JOB_TIMEOUT_SECONDS=300", "HORIZON_MAX_ORGANIZATION_STORAGE_BYTES=67108864",
        "HORIZON_MAX_UPLOAD_BYTES=16777216", "HORIZON_MAX_UNZIPPED_ARCHIVE_BYTES=33554432",
        "HORIZON_MAX_ARCHIVE_ENTRIES=1000", "HORIZON_MAX_IMPORT_TEMP_BYTES=50331648",
        "HORIZON_IMPORT_MEMORY_BYTES=2147483648", "HORIZON_IMPORT_TIMEOUT_SECONDS=60",
        "HORIZON_MAX_UPLOAD_PARTS=1000", "HORIZON_MAX_FORM_FIELDS=100",
        "HORIZON_API_CPUS=1", "HORIZON_API_MEMORY=2g", "HORIZON_API_PIDS=32",
        "HORIZON_WORKER_CPUS=1", "HORIZON_WORKER_MEMORY=2g", "HORIZON_WORKER_PIDS=32"
    )
    [System.IO.File]::WriteAllLines($EnvFile, $ComposeEnvLines, ([System.Text.UTF8Encoding]::new($false)))
    $ComposeBase = Get-ComposeArgs @()
    $ConfigResult = Invoke-Step "COMPOSE-01" "Resolve Compose configuration and verify QA isolation" "docker" ($ComposeBase + @("config", "--format", "json")) @{} 90 "Unique project/image; same image/build; synthetic mounts; queue modes and resource limits validated"
    $Config = $ConfigResult.Stdout | ConvertFrom-Json
    foreach ($ServiceName in @("app", "training-worker", "trainer")) {
        if (-not $Config.services.$ServiceName) { throw "Compose profile training did not resolve service $ServiceName." }
    }
    if ($Config.services.app.image -ne "horizon-runtime:$ImageTag" -or $Config.services.'training-worker'.image -ne "horizon-runtime:$ImageTag") { throw "Compose resolved a non-unique or local runtime image." }
    if ($Config.services.app.image -eq "horizon-runtime:local") { throw "Fail-closed: forbidden local image tag resolved." }
    if ($Config.services.app.build.args.HORIZON_BUILD_ID -ne $script:Commit) { throw "Compose build metadata does not contain the complete source SHA." }
    if (@($Config.services.app.ports).Count -ne 1 -or $Config.services.app.ports[0].host_ip -ne "127.0.0.1" -or [string]$Config.services.app.ports[0].published -ne [string]$Port) { throw "Compose must publish only the selected QA port on loopback." }
    if ($Config.services.app.environment.HORIZON_PERSISTENT_QUEUE -ne "1" -or $Config.services.'training-worker'.environment.HORIZON_PERSISTENT_QUEUE -ne "1" -or $Config.services.trainer.environment.HORIZON_PERSISTENT_QUEUE -ne "0") { throw "Compose queue profiles do not match the tested contracts." }
    foreach ($ServiceName in @("app", "training-worker")) {
        $ServiceConfig = $Config.services.$ServiceName
        if ($ServiceConfig.image -ne $Config.services.app.image) { throw "Services do not share one QA image." }
        if (-not $ServiceConfig.mem_limit -or -not $ServiceConfig.pids_limit) { throw "$ServiceName has no bounded memory/PID configuration." }
        if ($ServiceConfig.user -ne "1000:1000" -or -not $ServiceConfig.read_only -or @($ServiceConfig.cap_drop) -notcontains "ALL" -or @($ServiceConfig.security_opt) -notcontains "no-new-privileges:true" -or @($ServiceConfig.tmpfs | Where-Object { [string]$_ -like "/tmp:*" }).Count -eq 0) { throw "$ServiceName lacks the required non-root, read-only-root, capability-drop, no-new-privileges, or temporary-filesystem policy." }
        foreach ($Target in @("/app/models", "/app/reports", "/app/workspaces")) {
            $Mount = @($Config.services.$ServiceName.volumes | Where-Object { $_.target -eq $Target })
            if ($Mount.Count -ne 1 -or -not $Mount[0].source.StartsWith($QaRootCompose, [System.StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe or missing QA bind mount: $ServiceName $Target" }
        }
    }
    Add-Record "COMPOSE-02" "Assert profile, unique tag, full SHA, and synthetic data mounts" $ConfigResult.Command $ConfigResult.Duration "All assertions pass before any start" "Validated; no project data paths referenced" 0 "Resolved config held in memory only" "VALIDÉ"

    Invoke-Step "IMAGE-01" "Build isolated QA image" "docker" ($ComposeBase + @("build", "app")) @{} 1800 "Image horizon-runtime:$ImageTag built with OCI revision $script:Commit"
    $ImageInspect = Invoke-Step "IMAGE-02" "Verify unique image and OCI revision label" "docker" @("image", "inspect", "--format", "{{json .Config.Labels}}", "horizon-runtime:$ImageTag") @{} 30 "OCI revision equals full git SHA"
    $ImageRevision = Get-QaImageRevision $ImageInspect.Stdout
    if ($ImageRevision -ne $script:Commit) { throw "QA image revision label is absent or differs from the full source SHA." }
    $script:ComposeReady = $true
    $ComposeStarted = $true
    Invoke-Step "CONTAINER-01" "Start isolated API and training worker" "docker" ($ComposeBase + @("up", "--detach", "--no-build", "app", "training-worker")) @{} 180 "QA API and worker started; trainer is not run"

    $Deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    $Healthy = $false
    $HealthStates = @()
    while ((Get-Date) -lt $Deadline) {
        $Ps = Invoke-Native "docker" ($ComposeBase + @("ps", "--format", "json")) @{} 30
        if ($Ps.ExitCode -eq 0) {
            $HealthStates = @()
            foreach ($ServiceName in @("app", "training-worker")) {
                $CidResult = Invoke-Native "docker" ($ComposeBase + @("ps", "-q", $ServiceName)) @{} 30
                $Cid = $CidResult.Stdout.Trim()
                if (-not $Cid) { $HealthStates += "missing:$ServiceName"; continue }
                $StateResult = Invoke-Native "docker" @("inspect", "--format", "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}", $Cid) @{} 30
                $HealthStates += $StateResult.Stdout.Trim()
            }
            if ($HealthStates.Count -eq 2 -and $HealthStates[0] -match '^running healthy$' -and $HealthStates[1] -match '^running healthy$') { $Healthy = $true; break }
        }
        Start-Sleep -Seconds 2
    }
    Add-Record "CONTAINER-02" "Wait for app and worker healthchecks" "docker compose ps + docker inspect health" ([math]::Round(((Get-Date) - $StartedAt).TotalSeconds, 3)) "Both containers report running/healthy" ($HealthStates -join "; ") $(if ($Healthy) { 0 } else { 1 }) "Container state sampled until deadline" $(if ($Healthy) { "VALIDÉ" } else { "ÉCHEC" })
    if (-not $Healthy) { throw "API or training worker did not become healthy within $StartupTimeoutSeconds seconds." }

    $Live = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health/live" -TimeoutSec 5
    if ($Live.status -ne "ok" -or @($Live.PSObject.Properties.Name).Count -ne 1) { throw "Public liveness contract must contain only status=ok." }
    Add-Record "API-01" "Public liveness response" "GET /health/live" 0 "HTTP 200 and minimal status object" ($Live | ConvertTo-Json -Compress) 0 "No runtime metadata requested" "VALIDÉ"
    $Ready = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health/ready" -TimeoutSec 5
    $ReadyJson = $Ready | ConvertTo-Json -Compress
    if ($Ready.status -ne "ready" -or @($Ready.PSObject.Properties.Name).Count -ne 1) { throw "Public readiness contract must contain only status=ready." }
    Add-Record "API-02" "Public readiness contract remains minimal" "GET /health/ready" 0 "HTTP 200, exactly {status: ready}; no queue/build/worker metadata" $ReadyJson 0 "Verified response keys: status only" "VALIDÉ"

    $RuntimeCode = "import json; from src.workspace.resources import training_settings; from src.workspace.runtime import runtime_build_id; from src.workspace.jobs import persistent_queue; s=training_settings(); d=persistent_queue().dispatcher_status(expected_build_id=runtime_build_id()); print(json.dumps({'persistent_queue':s.persistent_queue,'dispatcher_ready':d.get('ready'),'artifact_consistent':d.get('artifact_consistent')}))"
    $AppContainerQuery = Invoke-Native "docker" ($ComposeBase + @("ps", "-q", "app")) @{} 30
    if ($AppContainerQuery.ExitCode -ne 0 -or [string]::IsNullOrWhiteSpace($AppContainerQuery.Stdout)) { throw "Could not resolve the QA app container ID for the private runtime check." }
    $AppContainerId = $AppContainerQuery.Stdout.Trim()
    $RuntimeArgs = Get-DockerExecArguments $AppContainerId @("python", "-c", $RuntimeCode)
    $InternalResult = Invoke-Step "RUNTIME-01" "Inspect privileged runtime diagnostics inside the QA container" "docker" $RuntimeArgs @{} 30 "Persistent mode and dispatcher/build consistency are true; no public endpoint exposes these fields"
    $Internal = $InternalResult.Stdout | ConvertFrom-Json
    if (-not $Internal.persistent_queue -or -not $Internal.dispatcher_ready -or -not $Internal.artifact_consistent) { throw "Internal dispatcher diagnostics indicate incompatible runtime state." }
    Add-Record "RUNTIME-02" "Validate worker protocol/build compatibility using container-local diagnostics" $InternalResult.Command $InternalResult.Duration "Persistent queue and dispatcher artifact consistent" ($InternalResult.Stdout.Trim()) 0 "docker exec only; endpoint remains minimal" "VALIDÉ"

    foreach ($ServiceName in @("app", "training-worker")) {
        $CidResult = Invoke-Native "docker" ($ComposeBase + @("ps", "-q", $ServiceName)) @{} 30
        if ($CidResult.ExitCode -ne 0 -or [string]::IsNullOrWhiteSpace($CidResult.Stdout)) { throw "Could not resolve the QA container ID for $ServiceName." }
        $Cid = $CidResult.Stdout.Trim()
        $UidArgs = Get-DockerExecArguments $Cid @("python", "-c", "import os; print(str(os.getuid()) + ':' + str(os.getgid()))")
        $Uid = Invoke-Step ("DOCKER-UID-" + $ServiceName) ("Record container UID for " + $ServiceName) "docker" $UidArgs @{} 30 "UID/GID recorded; root execution flagged, not concealed"
        $UidText = $Uid.Stdout.Trim()
        $UidStatus = if ($UidText -eq "1000:1000") { "VALIDÉ" } else { "ÉCHEC" }
        Add-Record ("DOCKER-UID-STATUS-" + $ServiceName) ("Verify fixed non-root UID/GID for " + $ServiceName) $Uid.Command $Uid.Duration "1000:1000" $UidText 0 "No bind-mount ownership or permissions changed" $UidStatus
        if ($UidStatus -ne "VALIDÉ") { throw "$ServiceName did not run as the required unprivileged UID/GID." }

        $SecurityResult = Invoke-Step ("DOCKER-SECURITY-" + $ServiceName) ("Inspect runtime security policy for " + $ServiceName) "docker" @("inspect", "--format", "{{json .HostConfig}}", $Cid) @{} 30 "ReadonlyRootfs, CapDrop=ALL, no-new-privileges, and /tmp tmpfs"
        $RuntimeHostConfig = $SecurityResult.Stdout | ConvertFrom-Json
        $TmpfsMount = $RuntimeHostConfig.Tmpfs.PSObject.Properties["/tmp"]
        $RuntimeSecurityValid = $RuntimeHostConfig.ReadonlyRootfs -and @($RuntimeHostConfig.CapDrop) -contains "ALL" -and @($RuntimeHostConfig.SecurityOpt) -contains "no-new-privileges:true" -and $null -ne $TmpfsMount
        Add-Record ("DOCKER-SECURITY-RESULT-" + $ServiceName) ("Classify runtime security policy for " + $ServiceName) $SecurityResult.Command $SecurityResult.Duration "Read-only root, no Linux capabilities, no-new-privileges, dedicated /tmp" ($SecurityResult.Stdout.Trim()) 0 "Docker inspect configuration; not a Windows ACL evaluation" $(if ($RuntimeSecurityValid) { "VALIDÉ" } else { "ÉCHEC" })
        if (-not $RuntimeSecurityValid) { throw "$ServiceName runtime security options differ from the validated Compose policy." }
    }

    $StorageProbeCode = @'
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

roots = [Path('/app/models'), Path('/app/reports'), Path('/app/workspaces')]
probe_files = []
connection = None
try:
    for root in roots:
        probe = root / '.horizon-qa-write-probe'
        with probe.open('xb') as target:
            target.write(b'qa')
        probe_files.append(probe)
    with tempfile.NamedTemporaryFile(dir='/tmp') as target:
        target.write(b'qa')
        target.flush()
    database = Path('/app/workspaces/.horizon-qa-wal-probe.sqlite')
    connection = sqlite3.connect(database)
    journal = connection.execute('PRAGMA journal_mode=WAL').fetchone()[0]
    connection.execute('CREATE TABLE probe(value INTEGER)')
    connection.execute('INSERT INTO probe VALUES (1)')
    connection.commit()
    wal_exists = Path(str(database) + '-wal').is_file()
    shm_exists = Path(str(database) + '-shm').is_file()
    if journal.lower() != 'wal' or not wal_exists or not shm_exists:
        raise AssertionError('SQLite WAL/SHM creation failed')
    child = subprocess.run([sys.executable, '-c', 'import os; assert os.getuid() == 1000 and os.getgid() == 1000'], check=True)
    print(json.dumps({'mounts_writable': True, 'tmp_writable': True, 'sqlite_wal': journal,
                      'sqlite_wal_file': wal_exists, 'sqlite_shm_file': shm_exists,
                      'nonroot_child': child.returncode == 0}))
finally:
    if connection is not None:
        connection.close()
    for path in probe_files:
        path.unlink(missing_ok=True)
    for suffix in ('', '-wal', '-shm'):
        Path('/app/workspaces/.horizon-qa-wal-probe.sqlite' + suffix).unlink(missing_ok=True)
'@
    $StorageProbeArgs = Get-DockerExecArguments $AppContainerId @("python", "-c", $StorageProbeCode)
    $StorageProbe = Invoke-Step "DOCKER-STORAGE-01" "Probe synthetic writable mounts, tmpfs, SQLite WAL/SHM and non-root subprocess" "docker" $StorageProbeArgs @{} 30 "Synthetic write probe cleans up; no existing files touched"
    $StorageProbeData = $StorageProbe.Stdout | ConvertFrom-Json
    if (-not $StorageProbeData.mounts_writable -or -not $StorageProbeData.tmp_writable -or $StorageProbeData.sqlite_wal -ne "wal" -or -not $StorageProbeData.sqlite_wal_file -or -not $StorageProbeData.sqlite_shm_file -or -not $StorageProbeData.nonroot_child) { throw "The non-root read-only-root runtime failed a synthetic storage or subprocess probe." }

    if (-not $SkipHostSuite) {
        $QaEnvironment = @{
            WORKSPACES_DIR = (Join-Path $QaRoot "host-workspaces")
            HORIZON_PERSISTENT_QUEUE = "0"
            HORIZON_WARMUP = "0"
            HORIZON_NUMERIC_THREADS = "1"
            OMP_NUM_THREADS = "1"
            OPENBLAS_NUM_THREADS = "1"
            MKL_NUM_THREADS = "1"
            HORIZON_IMPORT_MEMORY_BYTES = "2147483648"
            HORIZON_IMPORT_TIMEOUT_SECONDS = "60"
            HORIZON_PYTEST_CASE_REPORT = (Join-Path $ReportDir "pytest-cases.json")
        }
        New-Item -ItemType Directory -Path $QaEnvironment.WORKSPACES_DIR -Force | Out-Null
        $PytestResult = Invoke-Step "PYTEST-01" "Run full synthetic functional/security pytest suite with output redaction" $PythonExe @((Join-Path $Root "tests/run_pytest_redacted.py"), "-o", "addopts=", "-q") $QaEnvironment 2400 "Full pytest suite; per-case sanitized results stored in pytest-cases.json" -AllowFailure
        $CasesPath = Join-Path $ReportDir "pytest-cases.json"
        if (Test-Path -LiteralPath $CasesPath) {
            $CaseReport = Get-Content -LiteralPath $CasesPath -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($Case in $CaseReport.results) {
                Add-Record ([string]$Case.id) ([string]$Case.objective) ([string]$Case.command) ([double]$Case.duration_seconds) ([string]$Case.expected) ([string]$Case.actual) $Case.exit_code ([string]$Case.evidence) ([string]$Case.status)
            }
        }
        if ($PytestResult.ExitCode -ne 0) { throw "Synthetic functional/security pytest suite failed with exit code $($PytestResult.ExitCode)." }
    } else {
        Add-Record "PYTEST-01" "Run full host synthetic pytest suite" "-SkipHostSuite" 0 "Full suite runs by default" "Explicitly skipped" $null "Host suite omitted by caller" "NON EXÉCUTÉ"
    }

    $MemoryProbe = @'
import json
from pathlib import Path
values = {}
paths = {
    "current_bytes": ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    "peak_bytes": ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
}
for key, candidates in paths.items():
    for item in candidates:
        try:
            values[key] = int(Path(item).read_text().strip())
            break
        except (OSError, ValueError):
            continue
print(json.dumps(values))
'@
    $MemoryContainerQuery = Invoke-Native "docker" ($ComposeBase + @("ps", "-q", "app")) @{} 30
    if ($MemoryContainerQuery.ExitCode -ne 0 -or [string]::IsNullOrWhiteSpace($MemoryContainerQuery.Stdout)) { throw "Could not resolve the QA app container ID for the memory check." }
    $AppCidForMemory = $MemoryContainerQuery.Stdout.Trim()
    $MemoryArgs = Get-DockerExecArguments $AppCidForMemory @("python", "-c", $MemoryProbe)
    $MemoryResult = Invoke-Native "docker" $MemoryArgs @{} 30
    $MemoryData = $null
    try { $MemoryData = $MemoryResult.Stdout | ConvertFrom-Json } catch { }
    $MemoryStatus = if ($MemoryResult.ExitCode -eq 0 -and $null -ne $MemoryData -and $null -ne $MemoryData.PSObject.Properties["peak_bytes"]) { "VALIDÉ" } else { "PARTIEL" }
    Add-Record "RESOURCE-01" "Capture API container cgroup current/peak usage" $MemoryResult.Command $MemoryResult.Duration "Measured cgroup bytes; distinct from Python virtual address space" $MemoryResult.Stdout.Trim() $MemoryResult.ExitCode "Cgroup metric, when available; does not measure host test-process RSS" $MemoryStatus
    $AfterSuite = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health/live" -TimeoutSec 10
    if ($AfterSuite.status -ne "ok") { throw "API liveness failed after the synthetic test suite." }
    Add-Record "API-03" "Verify API remains responsive after test traffic" "GET /health/live" 0 "HTTP 200 with status=ok after tests/rejections" ($AfterSuite | ConvertTo-Json -Compress) 0 "Response content limited to the public liveness contract" "VALIDÉ"
}
catch {
    if (-not $Failure) { $Failure = $_.Exception.Message }
    if ($Failure -match "not installed|unavailable|not found|required|daemon|Compose v2|interpreter|full Git commit") { $Blocked = $true }
    $Diagnostics.Add((Protect-Text ("## failure`n" + $_.ToString())))
}
finally {
    if ($ComposeStarted -or $script:ComposeReady) {
        [void](Invoke-QaFinallyAction "diagnostic collection before stop" { Collect-ComposeDiagnostics })
        $StopOutcome = Invoke-QaFinallyAction "QA Compose stop" {
            Invoke-Native "docker" (Get-ComposeArgs @("stop", "--timeout", "30", "app", "training-worker")) @{} 120
        }
        $Stop = $StopOutcome.Value
        if ($StopOutcome.Succeeded -and $null -ne $Stop) {
            $StopStatus = if ($Stop.ExitCode -eq 0) { "VALIDÉ" } else { "ÉCHEC" }
            [void](Invoke-QaFinallyAction "record Compose stop" {
                Add-Record "CLEANUP-01" "Stop only this QA Compose project after diagnostic collection" $Stop.Command $Stop.Duration "QA services stopped; containers/image/volumes from other projects untouched" $(if ($Stop.ExitCode -eq 0) { "QA services stopped" } else { "Stop command failed" }) $Stop.ExitCode ($Stop.Stdout + $Stop.Stderr) $StopStatus
            })
            if ($Stop.ExitCode -ne 0) {
                Add-QaFinalizationFailure "QA Compose stop" "exit code $($Stop.ExitCode); resources are retained for inspection"
                [void](Invoke-QaFinallyAction "diagnostic collection after stop failure" { Collect-ComposeDiagnostics })
            }
        } else {
            [void](Invoke-QaFinallyAction "record Compose stop failure" {
                Add-Record "CLEANUP-01" "Stop only this QA Compose project after diagnostic collection" "docker compose stop" 0 "QA services stopped; containers/image/volumes from other projects untouched" "Stop command raised an exception" 1 ($script:SecondaryFailures -join "; ") "ÉCHEC"
            })
        }
        if ($StopOutcome.Succeeded -and $null -ne $Stop -and $Stop.ExitCode -eq 0) {
            $SqliteCode = @'
import json
import sqlite3
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
files = list(root.rglob("*.sqlite"))
results = []
for path in files:
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=15) as db:
        results.append(db.execute("PRAGMA integrity_check").fetchone()[0])
print(json.dumps({"count": len(results), "integrity": results}))
sys.exit(1 if any(result != "ok" for result in results) else 0)
'@
            $SqliteOutcome = Invoke-QaFinallyAction "read-only SQLite integrity check" {
                Invoke-Native $PythonExe @("-c", $SqliteCode, (Join-Path $QaRoot "workspaces")) @{} 60
            }
            if ($SqliteOutcome.Succeeded) {
                $SqliteResult = $SqliteOutcome.Value
                $SqliteData = $null
                try { $SqliteData = $SqliteResult.Stdout | ConvertFrom-Json } catch { }
                if ($SqliteResult.ExitCode -ne 0) { $SqliteStatus = "ÉCHEC"; Add-QaFinalizationFailure "SQLite integrity check" "read-only QA integrity_check returned nonzero" }
                elseif ($null -eq $SqliteData -or $SqliteData.count -eq 0) { $SqliteStatus = "PARTIEL" }
                else { $SqliteStatus = "VALIDÉ" }
                [void](Invoke-QaFinallyAction "record SQLite result" {
                    Add-Record "SQLITE-01" "Read-only integrity_check after stopping QA containers" $SqliteResult.Command $SqliteResult.Duration "All isolated QA SQLite files return ok" $SqliteResult.Stdout.Trim() $SqliteResult.ExitCode "Only runtime/workspaces under this QA run" $SqliteStatus
                })
            } else {
                [void](Invoke-QaFinallyAction "record SQLite check failure" {
                    Add-Record "SQLITE-01" "Read-only integrity_check after stopping QA containers" "python sqlite3 PRAGMA integrity_check" 0 "All isolated QA SQLite files return ok" "SQLite check could not run" 1 ($script:SecondaryFailures -join "; ") "ÉCHEC"
                })
            }
        }
    } elseif ($Failure) {
        [void](Invoke-QaFinallyAction "record unavailable cleanup" {
            Add-Record "CLEANUP-01" "Docker cleanup" "Not started" 0 "No QA containers to stop" "Docker stack never started" $null "No pre-existing resources touched" "NON EXÉCUTÉ"
        })
    }

    $StorageOutcome = Invoke-QaFinallyAction "measure isolated QA storage" { Measure-QaStorage $QaRoot }
    if ($StorageOutcome.Succeeded) {
        $Storage = $StorageOutcome.Value
        $StorageCode = if ($Storage.Status -eq "VALIDÉ") { 0 } else { $null }
        [void](Invoke-QaFinallyAction "record isolated QA storage" {
            Add-Record "TEMP-01" "Measure isolated QA storage after tests" "Get-ChildItem -Recurse under QA runtime only" 0 "All generated bytes confined to unique runtime directory" $(if ($null -eq $Storage.Bytes) { $Storage.Detail } else { "$($Storage.Bytes) bytes" }) $StorageCode $Storage.Detail $Storage.Status
        })
    }
    $ExpectedIds = @("GIT-01", "DOCKER-01", "DOCKER-02", "PY-02", "PY-03", "COMPOSE-01", "IMAGE-01", "IMAGE-02", "CONTAINER-01", "CONTAINER-02", "API-01", "API-02", "RUNTIME-01", "RESOURCE-01", "PYTEST-01", "SQLITE-01", "TEMP-01", "CLEANUP-01")
    foreach ($ExpectedId in $ExpectedIds) {
        if (@($Records | Where-Object { $_.id -eq $ExpectedId }).Count -eq 0) {
            [void](Invoke-QaFinallyAction "record not-executed check $ExpectedId" {
                Add-Record $ExpectedId "Expected QA check" "Not reached" 0 "Executed by the default recipe" "Not executed" $null "Earlier prerequisite or failure prevented execution" "NON EXÉCUTÉ"
            })
        }
    }
    $ReportOutcome = Invoke-QaFinallyAction "write QA reports" { Save-Reports }
    if ($ReportOutcome.Succeeded) {
        $ReportPaths = $ReportOutcome.Value
        Write-Output "QA status: $($script:ReportStatus)"
        Write-Output "Markdown report: $($ReportPaths.Markdown)"
        Write-Output "JSON report: $($ReportPaths.Json)"
        Write-Output "Sanitized diagnostics: $($ReportPaths.Diagnostics)"
    } else {
        $FallbackError = Protect-Text ($script:Failure + "`n" + ($script:SecondaryFailures -join "`n"))
        [void](Write-QaText (Join-Path $ReportDir "diagnostics-redacted.txt") $FallbackError)
        [void](Write-QaText (Join-Path $ReportDir "rapport.json") (([PSCustomObject]@{ status = if ($Blocked) { "BLOQUÉ" } else { "ÉCHEC" }; failure = $FallbackError; results = @($Records.ToArray()) }) | ConvertTo-Json -Depth 8))
        [void](Write-QaText (Join-Path $ReportDir "rapport.md") ("# Horizon Module 02 QA`n`nStatus: **ÉCHEC**`n`n" + $FallbackError))
        Write-Output "QA status: ÉCHEC (report generator failed)"
        Write-Output "Report directory: $ReportDir"
    }
}
exit (Get-QaExitCode $Failure $Blocked $script:ReportStatusCode)
