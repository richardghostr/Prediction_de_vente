$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }
$WorkspaceRoot = Join-Path $env:TEMP "horizon-training-windows-$PID"
$PreviousWorkspace = $env:WORKSPACES_DIR
$PreviousMaxWorkers = $env:HORIZON_MAX_WORKERS
$PreviousWarmup = $env:HORIZON_WARMUP
New-Item -ItemType Directory -Path $WorkspaceRoot -Force | Out-Null
$env:WORKSPACES_DIR = $WorkspaceRoot
$env:HORIZON_MAX_WORKERS = "1"
$env:HORIZON_WARMUP = "0"

Push-Location $Root
try {
    & $Python -m pytest -o addopts= -q `
        tests/unit/test_job_concurrency.py::test_process_lock_serializes_updates `
        tests/unit/test_job_concurrency.py::test_windows_parent_probe_is_released_before_process_start `
        tests/unit/test_job_concurrency.py::test_spawn_failure_is_not_left_queued `
        tests/unit/test_job_concurrency.py::test_worker_process_acquires_its_own_slot `
        tests/unit/test_job_concurrency.py::test_worker_slots_are_isolated_by_installation `
        tests/unit/test_job_concurrency.py::test_worker_slot_owner_crash_releases_capacity `
        tests/unit/test_job_concurrency.py::test_worker_slot_owner_survives_launcher_crash `
        tests/unit/test_training_queue.py::test_dispatcher_process_crash_releases_lease_without_redelivery `
        tests/unit/test_training_dispatcher.py::test_cancelled_child_keeps_capacity_until_process_exit `
        tests/integration/test_training_queue_e2e.py::test_api_to_registry_runs_real_ml_for_two_concurrent_companies `
        tests/integration/test_workspace_flow.py::test_job_completed_and_run_is_isolated
    if ($LASTEXITCODE -ne 0) {
        throw "Windows training lifecycle acceptance failed with exit code $LASTEXITCODE"
    }
    Write-Host "PASS: Windows process locks, worker-owned mutex capacity, historical and persistent modes, cancellation release, crash recovery and synthetic ML."
}
finally {
    Pop-Location
    if ($null -eq $PreviousWorkspace) {
        Remove-Item Env:WORKSPACES_DIR -ErrorAction SilentlyContinue
    }
    else {
        $env:WORKSPACES_DIR = $PreviousWorkspace
    }
    if ($null -eq $PreviousMaxWorkers) {
        Remove-Item Env:HORIZON_MAX_WORKERS -ErrorAction SilentlyContinue
    }
    else {
        $env:HORIZON_MAX_WORKERS = $PreviousMaxWorkers
    }
    if ($null -eq $PreviousWarmup) {
        Remove-Item Env:HORIZON_WARMUP -ErrorAction SilentlyContinue
    }
    else {
        $env:HORIZON_WARMUP = $PreviousWarmup
    }
    Remove-Item -LiteralPath $WorkspaceRoot -Recurse -Force -ErrorAction SilentlyContinue
}
