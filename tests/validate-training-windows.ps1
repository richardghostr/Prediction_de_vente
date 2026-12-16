$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }

$IsolatedEnvironmentNames = @(
    "WORKSPACES_DIR",
    "HORIZON_MAX_WORKERS",
    "HORIZON_MAX_QUEUE_LENGTH",
    "HORIZON_WARMUP",
    "HORIZON_PERSISTENT_QUEUE",
    "HORIZON_QUEUE_DB",
    "HORIZON_QUEUE_TOKEN",
    "HORIZON_QUEUE_FINGERPRINT",
    "HORIZON_WORKER_SUBPROCESS",
    "HORIZON_SLOT_PRECLAIMED",
    "HORIZON_NUMERIC_THREADS"
)
$InitialProcessEnvironment = [System.Environment]::GetEnvironmentVariables(
    [System.EnvironmentVariableTarget]::Process
)
$EnvironmentSnapshot = @{}
foreach ($Name in $IsolatedEnvironmentNames) {
    $Present = $InitialProcessEnvironment.Contains($Name)
    $Value = $null
    if ($Present) { $Value = [string]$InitialProcessEnvironment[$Name] }
    $EnvironmentSnapshot[$Name] = [PSCustomObject]@{ Present = $Present; Value = $Value }
}

$TempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
$WorkspaceRoot = Join-Path $TempRoot "horizon-training-windows-$PID-$([guid]::NewGuid().ToString('N'))"
$WorkspaceRootCreated = $false
$TestProcess = $null

try {
    New-Item -ItemType Directory -Path $WorkspaceRoot -ErrorAction Stop | Out-Null
    $WorkspaceRootCreated = $true

    $StartInfo = New-Object System.Diagnostics.ProcessStartInfo
    $StartInfo.FileName = $Python
    $StartInfo.WorkingDirectory = $Root
    $StartInfo.UseShellExecute = $false
    # Keep the caller untouched; Windows environment APIs can collapse empty and absent values.
    $ChildEnvironment = $StartInfo.EnvironmentVariables
    $ChildEnvironment["WORKSPACES_DIR"] = $WorkspaceRoot
    $ChildEnvironment["HORIZON_MAX_WORKERS"] = "1"
    $ChildEnvironment["HORIZON_MAX_QUEUE_LENGTH"] = "100"
    $ChildEnvironment["HORIZON_WARMUP"] = "0"
    $ChildEnvironment["HORIZON_PERSISTENT_QUEUE"] = "0"
    $ChildEnvironment["HORIZON_NUMERIC_THREADS"] = "1"
    foreach ($Name in @(
        "HORIZON_QUEUE_DB",
        "HORIZON_QUEUE_TOKEN",
        "HORIZON_QUEUE_FINGERPRINT",
        "HORIZON_WORKER_SUBPROCESS",
        "HORIZON_SLOT_PRECLAIMED"
    )) {
        [void]$ChildEnvironment.Remove($Name)
    }

    $TestTargets = @(
        "tests/unit/test_job_concurrency.py::test_process_lock_serializes_updates",
        "tests/unit/test_job_concurrency.py::test_windows_parent_probe_is_released_before_process_start",
        "tests/unit/test_job_concurrency.py::test_spawn_failure_is_not_left_queued",
        "tests/unit/test_job_concurrency.py::test_worker_process_acquires_its_own_slot",
        "tests/unit/test_job_concurrency.py::test_worker_slots_are_isolated_by_installation",
        "tests/unit/test_job_concurrency.py::test_worker_slot_owner_crash_releases_capacity",
        "tests/unit/test_job_concurrency.py::test_worker_slot_owner_survives_launcher_crash",
        "tests/unit/test_training_queue.py::test_dispatcher_process_crash_releases_lease_without_redelivery",
        "tests/unit/test_training_dispatcher.py::test_cancelled_child_keeps_capacity_until_process_exit",
        "tests/integration/test_training_queue_e2e.py::test_api_to_registry_runs_real_ml_for_two_concurrent_companies",
        "tests/integration/test_workspace_flow.py::test_job_completed_and_run_is_isolated"
    )
    $TestArguments = @("tests/run_pytest_redacted.py", "-o", "addopts=", "-q") + $TestTargets
    $StartInfo.Arguments = $TestArguments -join " "

    $TestProcess = New-Object System.Diagnostics.Process
    $TestProcess.StartInfo = $StartInfo
    if (-not $TestProcess.Start()) {
        throw "Could not start the Windows training lifecycle acceptance process."
    }
    $TestProcess.WaitForExit()
    if ($TestProcess.ExitCode -ne 0) {
        throw "Windows training lifecycle acceptance failed with exit code $($TestProcess.ExitCode)"
    }
    Write-Host "PASS: Windows process locks, worker-owned mutex capacity, historical and persistent modes, cancellation release, crash recovery and synthetic ML."
}
finally {
    try {
        if ($null -ne $TestProcess) { $TestProcess.Dispose() }
        if ($WorkspaceRootCreated) {
            $ResolvedTempRoot = [System.IO.Path]::GetFullPath($TempRoot).TrimEnd(
                [System.IO.Path]::DirectorySeparatorChar
            ) + [System.IO.Path]::DirectorySeparatorChar
            $ResolvedWorkspaceRoot = [System.IO.Path]::GetFullPath($WorkspaceRoot)
            if (-not $ResolvedWorkspaceRoot.StartsWith(
                $ResolvedTempRoot, [System.StringComparison]::OrdinalIgnoreCase
            )) {
                throw "Refusing to remove a workspace outside the system temporary directory."
            }
            Remove-Item -LiteralPath $ResolvedWorkspaceRoot -Recurse -Force -ErrorAction Stop
            if (Test-Path -LiteralPath $ResolvedWorkspaceRoot) {
                throw "Temporary training workspace cleanup failed."
            }
        }
    }
    finally {
        $CurrentProcessEnvironment = [System.Environment]::GetEnvironmentVariables(
            [System.EnvironmentVariableTarget]::Process
        )
        foreach ($Name in $EnvironmentSnapshot.Keys) {
            $State = $EnvironmentSnapshot[$Name]
            $Present = $CurrentProcessEnvironment.Contains($Name)
            if ($Present -ne $State.Present) {
                throw "Caller environment variable presence changed during validation: $Name"
            }
            if ($Present -and [string]$CurrentProcessEnvironment[$Name] -cne [string]$State.Value) {
                throw "Caller environment variable value changed during validation: $Name"
            }
        }
    }
}
