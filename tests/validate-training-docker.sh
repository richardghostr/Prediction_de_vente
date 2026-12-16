#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
if ! command -v docker >/dev/null 2>&1; then
  printf '%s\n' 'BLOCKED: Docker CLI is not installed.' >&2
  exit 2
fi
if ! docker compose version >/dev/null 2>&1; then
  printf '%s\n' 'BLOCKED: Docker Compose v2 plugin is not installed.' >&2
  exit 2
fi
if ! docker info >/dev/null 2>&1; then
  printf '%s\n' 'BLOCKED: Docker daemon is unavailable.' >&2
  exit 2
fi
command -v curl >/dev/null 2>&1 || { printf '%s\n' 'BLOCKED: curl is required.' >&2; exit 2; }

TMP_ROOT="$(mktemp -d)"
export TMP_ROOT
export HORIZON_ACCEPTANCE_PORT="${HORIZON_ACCEPTANCE_PORT:-18080}"
export HORIZON_BUILD_ID="${HORIZON_BUILD_ID:-$(git -C "$ROOT" rev-parse --short HEAD)}"
PROJECT="horizon-training-acceptance-${$}"
OVERRIDE="$TMP_ROOT/compose.override.yml"
cat > "$OVERRIDE" <<'YAML'
services:
  app:
    ports:
      - "127.0.0.1:${HORIZON_ACCEPTANCE_PORT}:8000"
    environment:
      HORIZON_PERSISTENT_QUEUE: "1"
      HORIZON_ACCESS_USER: ""
      HORIZON_ACCESS_PASSWORD: ""
    volumes:
      - "${TMP_ROOT}/models:/app/models"
      - "${TMP_ROOT}/reports:/app/reports"
      - "${TMP_ROOT}/workspaces:/app/workspaces"
  training-worker:
    volumes:
      - "${TMP_ROOT}/models:/app/models"
      - "${TMP_ROOT}/reports:/app/reports"
      - "${TMP_ROOT}/workspaces:/app/workspaces"
YAML
mkdir -p "$TMP_ROOT/models" "$TMP_ROOT/reports" "$TMP_ROOT/workspaces"
COMPOSE=(docker compose --project-name "$PROJECT" -f "$ROOT/docker-compose.yml" -f "$OVERRIDE")
cleanup() {
  "${COMPOSE[@]}" down --volumes --remove-orphans >/dev/null 2>&1 || true
  rm -rf -- "$TMP_ROOT"
}
trap cleanup EXIT

"${COMPOSE[@]}" config --format json > "$TMP_ROOT/compose.json"
python3 - "$TMP_ROOT/compose.json" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
app = config["services"]["app"]
worker = config["services"]["training-worker"]
for target in ("/app/models", "/app/reports", "/app/workspaces"):
    app_source = next(v["source"] for v in app["volumes"] if v["target"] == target)
    worker_source = next(v["source"] for v in worker["volumes"] if v["target"] == target)
    assert app_source == worker_source, (target, app_source, worker_source)
assert app["image"] == worker["image"], (app.get("image"), worker.get("image"))
assert app["build"] == worker["build"], "API and worker do not share a build definition"
assert app["environment"]["HORIZON_PERSISTENT_QUEUE"] == "1"
assert worker["environment"]["HORIZON_PERSISTENT_QUEUE"] == "1"
assert config["services"]["trainer"]["environment"]["HORIZON_PERSISTENT_QUEUE"] == "0"
assert float(app["cpus"]) > 0, app.get("cpus")
assert app.get("mem_limit"), "app has no memory limit"
assert app.get("pids_limit"), "app has no PID limit"
assert float(worker["cpus"]) > 0, worker.get("cpus")
assert worker.get("mem_limit"), "training-worker has no memory limit"
assert worker.get("pids_limit"), "training-worker has no PID limit"
assert "/health/ready" in app.get("healthcheck", {}).get("test", [])[-1], "API readiness healthcheck is missing"
assert worker.get("healthcheck", {}).get("test"), "dispatcher healthcheck is missing"
print("Compose config: one image, matching queue mode, shared mounts, limits and readiness checks")
PY

"${COMPOSE[@]}" build app
"${COMPOSE[@]}" up -d --force-recreate app training-worker
wait_healthy() {
  local service="$1" cid status
  for _ in $(seq 1 90); do
    cid="$("${COMPOSE[@]}" ps -q "$service")"
    if [[ -n "$cid" ]]; then
      status="$(docker inspect --format '{{.State.Health.Status}}' "$cid" 2>/dev/null || true)"
      [[ "$status" == "healthy" ]] && return 0
    fi
    sleep 2
  done
  "${COMPOSE[@]}" ps
  printf 'BLOCKED: %s did not become healthy.\n' "$service" >&2
  return 1
}
wait_healthy app
wait_healthy training-worker
APP_CID="$("${COMPOSE[@]}" ps -q app)"
WORKER_CID="$("${COMPOSE[@]}" ps -q training-worker)"
curl -fsS "http://127.0.0.1:${HORIZON_ACCEPTANCE_PORT}/health/ready" > "$TMP_ROOT/runtime.json"
python3 - "$TMP_ROOT/runtime.json" <<'PY'
import json
import sys

runtime = json.load(open(sys.argv[1], encoding="utf-8"))
assert runtime["status"] == "ready", runtime
assert runtime["training_mode"] == "persistent", runtime
assert runtime["dispatcher"]["ready"], runtime
assert runtime["dispatcher"]["artifact_consistent"], runtime
print("Runtime readiness: API and worker protocol/build identities agree")
PY
APP_UID="$(docker exec "$APP_CID" python -c 'import os; print(os.getuid())')"
WORKER_UID="$(docker exec "$WORKER_CID" python -c 'import os; print(os.getuid())')"
printf 'Container process UIDs: app=%s training-worker=%s\n' "$APP_UID" "$WORKER_UID"
if [[ "$APP_UID" == "0" || "$WORKER_UID" == "0" ]]; then
  printf '%s\n' 'RISK: one or more services run as root; verify the mount permissions before proposing a non-root UID/GID.'
fi
docker inspect "$APP_CID" "$WORKER_CID" > "$TMP_ROOT/containers.json"
python3 - "$TMP_ROOT/containers.json" <<'PY'
import json
import sys

app, worker = json.load(open(sys.argv[1], encoding="utf-8"))
assert app["Image"] == worker["Image"], (app["Image"], worker["Image"])
app_env = dict(value.split("=", 1) for value in app["Config"]["Env"] if "=" in value)
worker_env = dict(value.split("=", 1) for value in worker["Config"]["Env"] if "=" in value)
assert app_env["HORIZON_PERSISTENT_QUEUE"] == worker_env["HORIZON_PERSISTENT_QUEUE"] == "1"
assert app_env["HORIZON_BUILD_ID"] == worker_env["HORIZON_BUILD_ID"]
labels = app.get("Config", {}).get("Labels") or {}
assert labels.get("org.opencontainers.image.revision") == app_env["HORIZON_BUILD_ID"]
for target in ("/app/models", "/app/reports", "/app/workspaces"):
    app_source = next(m["Source"] for m in app["Mounts"] if m["Destination"] == target)
    worker_source = next(m["Source"] for m in worker["Mounts"] if m["Destination"] == target)
    assert app_source == worker_source, (target, app_source, worker_source)
print("Running containers share one immutable image, build ID, queue mode and all required bind mounts")
PY
curl -fsS "http://127.0.0.1:${HORIZON_ACCEPTANCE_PORT}/api/spaces" > "$TMP_ROOT/spaces.json"
"${COMPOSE[@]}" restart app training-worker
wait_healthy app
wait_healthy training-worker
curl -fsS "http://127.0.0.1:${HORIZON_ACCEPTANCE_PORT}/api/spaces" > /dev/null
printf '%s\n' 'PASS: Compose config/build, API+dispatcher health, shared volumes, resource limits, restart and shutdown.'
