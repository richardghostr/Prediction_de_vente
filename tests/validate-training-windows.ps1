$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$WorkspaceRoot = Join-Path $env:TEMP "horizon-training-windows-$PID"
$PreviousWorkspace = $env:WORKSPACES_DIR
New-Item -ItemType Directory -Path $WorkspaceRoot -Force | Out-Null
$env:WORKSPACES_DIR = $WorkspaceRoot
$env:HORIZON_MAX_WORKERS = "1"
$env:HORIZON_WARMUP = "0"

Push-Location $Root
try {
    python -m pytest -q `
        tests/unit/test_job_concurrency.py::test_process_lock_serializes_updates `
        tests/unit/test_job_concurrency.py::test_worker_slot_handoff_keeps_capacity_reserved `
        tests/unit/test_training_queue.py::test_dispatcher_process_crash_releases_lease_without_redelivery
    if ($LASTEXITCODE -ne 0) {
        throw "Windows process-lock/handle acceptance failed with exit code $LASTEXITCODE"
    }
    Write-Host "PASS: Windows lock contention, inherited worker-slot handle, and dispatcher crash recovery."
}
finally {
    Pop-Location
    if ($null -eq $PreviousWorkspace) {
        Remove-Item Env:WORKSPACES_DIR -ErrorAction SilentlyContinue
    }
    else {
        $env:WORKSPACES_DIR = $PreviousWorkspace
    }
    Remove-Item -LiteralPath $WorkspaceRoot -Recurse -Force -ErrorAction SilentlyContinue
}
