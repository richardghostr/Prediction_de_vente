#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
REPORT_PARENT="${HORIZON_QA_OUTPUT_ROOT:-${TMPDIR:-/tmp}/horizon-module02-qa}"
RUN_ID="$(date -u +%Y%m%dT%H%M%S)-$$-$RANDOM"
RUN_ID="$(printf '%s' "$RUN_ID" | tr '[:upper:]' '[:lower:]')"
PROJECT="horizon-qa-${RUN_ID}"
IMAGE_TAG="qa-${RUN_ID}"
REPORT_DIR="$REPORT_PARENT/$RUN_ID"
case "$(cd -- "$REPORT_DIR" 2>/dev/null || mkdir -p "$REPORT_DIR" && cd -- "$REPORT_DIR" && pwd)" in
  "$ROOT"|"$ROOT"/*) printf '%s\\n' 'BLOCKED: QA reports and runtime must be outside the repository.' >&2; exit 2 ;;
esac
QA_ROOT="$REPORT_DIR/runtime"
RECORDS="$REPORT_DIR/results.ndjson"
DIAGNOSTICS="$REPORT_DIR/diagnostics-redacted.txt"
ENV_FILE="$REPORT_DIR/compose.qa.env"
OVERRIDE="$REPORT_DIR/compose.qa.yml"
mkdir -p "$QA_ROOT/models" "$QA_ROOT/reports" "$QA_ROOT/workspaces"
# Options lues avant la purge des variables HORIZON_* (plus bas) : recette de bout en bout et suite hôte.
QA_E2E="${HORIZON_QA_E2E:-0}"
QA_SKIP_PYTEST="${HORIZON_QA_SKIP_PYTEST:-0}"
# Linux : les bind mounts conservent les droits de l'hôte. Le dossier QA (et lui seul) est attribué à l'UID/GID
# fixe des conteneurs (1000:1000) ; Docker Desktop (Windows/macOS) n'en a pas besoin.
QA_OWNER_FIX="non requis"
if [[ "$(uname -s)" == Linux && "$(id -u)" != 1000 ]]; then
  if sudo -n chown -R 1000:1000 "$QA_ROOT" 2>/dev/null; then QA_OWNER_FIX="chown 1000:1000 (sudo)"; else QA_OWNER_FIX="impossible"; fi
fi
: > "$RECORDS"
: > "$DIAGNOSTICS"

PYTHON_CMD=()
PYTHON_VERSION=""
COMPOSE_STARTED=0
FAILURE=0
BLOCKED=0
PORT=""
COMMIT=""

probe_python() {
  local version
  if version="$("$@" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)"; then
    if [[ "$version" =~ ^3\.(1[1-9]|[2-9][0-9])\.[0-9]+$ ]]; then PYTHON_CMD=("$@"); PYTHON_VERSION="$version"; return 0; fi
  fi
  return 1
}

if [[ -n "${HORIZON_QA_PYTHON:-}" ]] && command -v "$HORIZON_QA_PYTHON" >/dev/null 2>&1; then
  probe_python "$HORIZON_QA_PYTHON" || true
fi
if ((${#PYTHON_CMD[@]} == 0)) && command -v py >/dev/null 2>&1; then
  probe_python py -3.11 || probe_python py -3.14 || true
fi
if ((${#PYTHON_CMD[@]} == 0)); then
  for candidate in python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && probe_python "$candidate"; then break; fi
  done
fi

if ((${#PYTHON_CMD[@]} == 0)); then
  printf '%s\n' 'BLOCKED: Python 3.11 or experimental Python 3.14 is unavailable.' >&2
  printf '{"status":"BLOQUÉ","status_code":"BLOCKED","reason":"No supported Python interpreter found","results":[]}\n' > "$REPORT_DIR/rapport.json"
  printf '# Horizon QA\n\nStatus: BLOQUÉ — Python 3.11/3.14 absent.\n' > "$REPORT_DIR/rapport.md"
  exit 2
fi

py_run() { "${PYTHON_CMD[@]}" "$@"; }
# Lecture hôte du volume QA : sous Linux, après attribution du dossier QA à 1000:1000, l'hôte lit avec cet UID
# (une base SQLite en WAL exige l'accès au répertoire, même en lecture seule).
py_owner_run() {
  if [[ "$QA_OWNER_FIX" == chown* ]]; then
    sudo -n -u '#1000' -g '#1000' env HOME=/tmp PYTHONDONTWRITEBYTECODE=1 \
      "$(readlink -f "$(command -v "${PYTHON_CMD[0]}")")" "$@"
  else
    py_run "$@"
  fi
}
redact() {
  py_run -c 'import runpy,sys; r=runpy.run_path("tests/run_pytest_redacted.py"); sys.stdout.write(r["redact_output"](sys.stdin.read()))'
}

record_test() {
  local id="$1" objective="$2" command="$3" duration="$4" expected="$5" actual="$6" code="$7" evidence="$8" status="$9"
  py_run -c 'import json,runpy,sys; r=runpy.run_path("tests/run_pytest_redacted.py"); f=open(sys.argv[1],"a",encoding="utf-8"); codes={"VALIDÉ":"PASS","ÉCHEC":"FAIL","PARTIEL":"PARTIAL","NON EXÉCUTÉ":"NOT_RUN","BLOQUÉ":"BLOCKED","DÉLÉGUÉ":"DELEGATED"}; code=codes[sys.argv[10]]; f.write(json.dumps(dict(id=sys.argv[2],objective=r["redact_output"](sys.argv[3]),command=r["redact_output"](sys.argv[4]),duration_seconds=float(sys.argv[5]),expected=r["redact_output"](sys.argv[6]),actual=r["redact_output"](sys.argv[7]),exit_code=None if sys.argv[8]=="None" else int(sys.argv[8]),evidence=r["redact_output"](sys.argv[9]),status=sys.argv[10],status_code=code),ensure_ascii=False)+"\n"); f.close()' \
    "$RECORDS" "$id" "$objective" "$command" "$duration" "$expected" "$actual" "$code" "$evidence" "$status"
}

if [[ "$PYTHON_VERSION" == 3.11.* ]]; then
  record_test "PY-01" "Resolve supported QA interpreter" "Python $PYTHON_VERSION" 0 "Python 3.11 supported baseline" "$PYTHON_VERSION selected" 0 "Runtime lock reused across Linux/Docker and Windows CI" "VALIDÉ"
else
  record_test "PY-01" "Resolve supported QA interpreter" "Python $PYTHON_VERSION" 0 "Python 3.11 supported; 3.14 experiment; other minors exploratory" "$PYTHON_VERSION selected" 0 "Pinned runtime lock attempted; compatibility not official" "PARTIEL"
fi

run_step() {
  local id="$1" objective="$2" expected="$3"; shift 3
  local start end output code safe duration status command
  start="$(date +%s)"
  command="$*"
  if output="$("$@" 2>&1)"; then code=0; else code=$?; fi
  end="$(date +%s)"
  duration=$((end-start))
  safe="$(printf '%s' "$output" | redact)"
  if ((code != 0)); then printf '## failed command: %s\n%s\n\n' "$command" "$safe" >> "$DIAGNOSTICS"; fi
  if ((${#safe} > 5000)); then safe="${safe:0:5000} [truncated after redaction]"; fi
  if ((code == 0)); then status="VALIDÉ"; else status="ÉCHEC"; fi
  record_test "$id" "$objective" "$command" "$duration" "$expected" "$([[ $code == 0 ]] && printf success || printf failure)" "$code" "$safe" "$status"
  [[ -z "$safe" ]] || printf '%s\n' "$safe"
  return "$code"
}

save_diagnostic() {
  local title="$1"; shift
  local output
  if output="$("$@" 2>&1)"; then :; else output="$output (exit=$?)"; fi
  printf '## %s\n%s\n\n' "$title" "$(printf '%s' "$output" | redact)" >> "$DIAGNOSTICS"
}

write_reports() {
  py_run - "$RECORDS" "$REPORT_DIR" "$RUN_ID" "$PROJECT" "$IMAGE_TAG" "$COMMIT" "$PYTHON_VERSION" "$PORT" "$FAILURE" "$BLOCKED" <<'PY'
import json, pathlib, sys
records_path, report_dir, run_id, project, image_tag, commit, py_version, port, failure, blocked = sys.argv[1:]
root = pathlib.Path(report_dir)
records = [json.loads(line) for line in pathlib.Path(records_path).read_text(encoding="utf-8").splitlines() if line.strip()]
expected = [
    ("GIT-01", "Full source SHA", "git rev-parse HEAD"),
    ("COMPOSE-01", "Compose profile and isolation assertions", "docker compose config --format json"),
    ("IMAGE-01", "Unique QA image build and OCI revision", "docker compose build app"),
    ("CONTAINER-01", "Start app and training-worker", "docker compose up -d app training-worker"),
    ("CONTAINER-02-app", "API healthcheck", "docker inspect health status"),
    ("CONTAINER-02-training-worker", "Worker healthcheck", "docker inspect health status"),
    ("API-01", "Public liveness contract", "GET /health/live"),
    ("API-02", "Public minimal readiness contract", "GET /health/ready"),
    ("RUNTIME-01", "Protected internal dispatcher/build diagnostics", "docker exec app python -c <diagnostics>"),
    ("DOCKER-UID-app", "API effective container UID", "docker exec app id"),
    ("DOCKER-UID-training-worker", "Worker effective container UID", "docker exec training-worker id"),
    ("PYTEST-01", "Synthetic functional and security pytest suite", "python tests/run_pytest_redacted.py -q"),
    ("DOCKER-RESTART", "Restart and recheck API/worker", "docker compose restart app training-worker"),
    ("SQLITE-01", "SQLite integrity after QA stop", "sqlite3 PRAGMA integrity_check (QA-only DBs)"),
    ("TEMP-01", "Synthetic temporary storage usage", "QA runtime directory size"),
    ("CLEANUP-01", "Stop only this QA Compose project", "docker compose stop app training-worker"),
]
seen = {item["id"] for item in records}
for test_id, objective, command in expected:
    if test_id not in seen:
        records.append(dict(id=test_id, objective=objective, command=command, duration_seconds=0,
                            expected="Executed by the default recipe", actual="Not reached", exit_code=None,
                            evidence="No result was produced before the run stopped.", status="NON EXÉCUTÉ", status_code="NOT_RUN"))
# Seuls les contrôles explicitement délégués à une autre CI du même SHA peuvent être « DÉLÉGUÉ » ; toute autre
# délégation est requalifiée « NON EXÉCUTÉ » (le rapport ne doit jamais verdir un contrôle non prouvé).
DELEGABLE = {"PYTEST-01": "job `test` de .github/workflows/ci.yml (suite complète, même SHA)"}
for item in records:
    if item["status_code"] == "DELEGATED" and item["id"] not in DELEGABLE:
        item.update(status="NON EXÉCUTÉ", status_code="NOT_RUN")
delegated = [item["id"] for item in records if item["status_code"] == "DELEGATED"]
status_codes = {item["status_code"] for item in records} - {"DELEGATED"}
if failure == "1": status_code = "BLOCKED" if blocked == "1" else "FAIL"
elif "FAIL" in status_codes: status_code = "FAIL"
elif "BLOCKED" in status_codes: status_code = "BLOCKED"
elif "PARTIAL" in status_codes or "NOT_RUN" in status_codes: status_code = "PARTIAL"
else: status_code = "PASS"
status = {"PASS":"VALIDÉ", "FAIL":"ÉCHEC", "PARTIAL":"PARTIEL", "NOT_RUN":"NON EXÉCUTÉ", "BLOCKED":"BLOQUÉ"}[status_code]
if status_code == "PASS" and delegated: status = "VALIDÉ (contrôles Docker) — délégués : " + ", ".join(delegated)
summary = dict(qa_id=run_id, compose_project=project, image=f"horizon-runtime:{image_tag}", git_commit=commit,
               python=py_version, host_port=port, status=status, status_code=status_code, results=records,
               delegated={i: DELEGABLE[i] for i in delegated},
               diagnostics_file="diagnostics-redacted.txt", raw_logs_retained=False)
(root / "rapport.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
lines = ["# Horizon Module 02 — validation Docker", "", f"- QA: `{run_id}`", f"- Commit: `{commit}`",
         f"- Image: `horizon-runtime:{image_tag}`", f"- Python: `{py_version}`", f"- Port local: `{port}`",
         f"- Résultat: **{status}** — code: {status_code}"] + [f"- Délégué : `{i}` → {DELEGABLE[i]} (à vérifier dans les checks du même SHA)" for i in delegated] + ["", "| ID | Objectif | Commande | Durée (s) | Attendu | Obtenu | Code | Statut | Preuve |",
         "|---|---|---|---:|---|---|---:|---|---|"]
for item in records:
    values = [item.get("id"), item.get("objective"), item.get("command"), item.get("duration_seconds"),
              item.get("expected"), item.get("actual"), item.get("exit_code"), item.get("status"), item.get("evidence")]
    lines.append("| " + " | ".join(str(value if value is not None else "—").replace("|", "\\|").replace("\n", "<br>") for value in values) + " |")
lines += ["", "Les preuves et diagnostics sont filtrés des secrets. Aucun journal brut n'est conservé."]
(root / "rapport.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(status_code)
PY
}

finish() {
  local original_status=$?
  trap - EXIT
  set +e
  if ((COMPOSE_STARTED)); then
    save_diagnostic "compose state before stop" "${COMPOSE[@]}" ps -a
    save_diagnostic "API and worker logs before stop" "${COMPOSE[@]}" logs --no-color --tail 150 app training-worker
    save_diagnostic "resource snapshot before stop" "${COMPOSE[@]}" stats --no-stream
    local ids cid
    ids="$("${COMPOSE[@]}" ps -q app training-worker 2>/dev/null)"
    while IFS= read -r cid; do
      [[ -z "$cid" ]] || save_diagnostic "container $cid state and limits" docker inspect --format '{{json .State}} {{.HostConfig.Memory}} {{.HostConfig.PidsLimit}} {{.Config.User}}' "$cid"
    done <<< "$ids"
    local start end stop_code stop_output
    start="$(date +%s)"
    stop_output="$("${COMPOSE[@]}" stop --timeout 30 app training-worker 2>&1)"
    stop_code=$?
    end="$(date +%s)"
    record_test "CLEANUP-01" "Stop only the unique QA Compose project" "docker compose stop --timeout 30 app training-worker" "$((end-start))" "QA containers stopped; images, volumes and other projects preserved" "$([[ $stop_code == 0 ]] && printf stopped || printf stop-failed)" "$stop_code" "$(printf '%s' "$stop_output" | redact)" "$([[ $stop_code == 0 ]] && printf VALIDÉ || printf ÉCHEC)"
    if ((stop_code != 0)); then
      FAILURE=1
      save_diagnostic "stop failure" printf '%s' "$(printf '%s' "$stop_output" | redact)"
    else
      local sqlite_output sqlite_code sqlite_count sqlite_status
      sqlite_code='import json,sqlite3,sys; from pathlib import Path; root=Path(sys.argv[1]).resolve(); files=list(root.rglob("*.sqlite")); out=[]; [out.append(db.execute("PRAGMA integrity_check").fetchone()[0]) for p in files for db in [sqlite3.connect(p.as_uri()+"?mode=ro",uri=True,timeout=15)]]; print(json.dumps({"count":len(files),"integrity":out})); sys.exit(1 if any(x!="ok" for x in out) else 0)'
      if sqlite_output="$(py_owner_run -c "$sqlite_code" "$QA_ROOT/workspaces" 2>&1)"; then
        sqlite_status="$(printf '%s' "$sqlite_output" | py_run -c 'import json,sys; x=json.load(sys.stdin); print("PARTIEL" if x["count"]==0 else "VALIDÉ")')"
        record_test "SQLITE-01" "Read-only SQLite integrity after stopping QA containers" "python PRAGMA integrity_check" 0 "All QA databases intact after clean stop" "$(printf '%s' "$sqlite_output" | redact)" 0 "Only isolated QA workspace database files inspected" "$sqlite_status"
      else
        record_test "SQLITE-01" "Read-only SQLite integrity after stopping QA containers" "python PRAGMA integrity_check" 0 "All QA databases intact after clean stop" "Integrity check failed: $(printf '%s' "$sqlite_output" | tail -c 600 | redact)" 1 "Only isolated QA workspace database files inspected" "ÉCHEC"
        FAILURE=1
      fi
    fi
  else
    record_test "CLEANUP-01" "No QA container cleanup required" "not started" 0 "No non-QA resource modified" "No QA containers started" None "No cleanup command issued" "NON EXÉCUTÉ"
  fi
  local report_status_code
  report_status_code="$(write_reports 2>/dev/null | tail -n 1)"
  printf 'QA status code: %s\nMarkdown: %s/rapport.md\nJSON: %s/rapport.json\nSanitized diagnostics: %s\n' \
    "$report_status_code" "$REPORT_DIR" "$REPORT_DIR" "$DIAGNOSTICS"
  if ((original_status != 0)); then exit "$original_status"; fi
  case "$report_status_code" in PASS) exit 0 ;; PARTIAL) exit 2 ;; BLOCKED) exit 2 ;; *) exit 1 ;; esac
}
trap finish EXIT

if ! command -v docker >/dev/null 2>&1; then
  BLOCKED=1; FAILURE=1
  record_test "DOCKER-01" "Docker CLI and Engine prerequisites" "command -v docker" 0 "Docker CLI installed" "Docker CLI missing" None "No container action attempted" "BLOQUÉ"
  exit 2
fi
if ! docker compose version >/dev/null 2>&1; then
  BLOCKED=1; FAILURE=1
  record_test "DOCKER-02" "Docker Compose v2 prerequisite" "docker compose version" 0 "Compose v2 available" "Compose plugin missing" None "No container action attempted" "BLOQUÉ"
  exit 2
fi
if ! run_step "DOCKER-03" "Verify Docker daemon" "Docker Engine responds" docker info --format '{{.ServerVersion}}'; then
  BLOCKED=1; FAILURE=1
  record_test "DOCKER-04" "Daemon availability classification" "docker info" 0 "Daemon available" "Daemon unavailable" None "No project started" "BLOQUÉ"
  exit 2
fi

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
if [[ ! "$COMMIT" =~ ^[0-9a-fA-F]{40}$ ]]; then
  BLOCKED=1; FAILURE=1
  record_test "GIT-01" "Identify the full source SHA" "git rev-parse HEAD" 0 "40-character SHA" "Could not resolve SHA" None "No build attempted" "BLOQUÉ"
  exit 2
fi
if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
  BLOCKED=1; FAILURE=1
  record_test "GIT-02" "Ensure build source matches OCI SHA" "git status --porcelain" 0 "Clean worktree" "Dirty worktree; commit first to avoid inaccurate OCI revision" 1 "Build not started" "BLOQUÉ"
  exit 2
fi
record_test "GIT-01" "Identify full source SHA" "git rev-parse HEAD" 0 "Full 40-character source SHA" "$COMMIT" 0 "Used for OCI revision label" "VALIDÉ"
record_test "VOLUME-01" "Align only the QA bind-mount root with the container UID/GID" "chown QA root" 0 "Container UID 1000 can write its synthetic volumes" "$QA_OWNER_FIX" 0 "Only the unique QA directory; never real data" "$([[ $QA_OWNER_FIX == impossible ]] && printf BLOQUÉ || printf VALIDÉ)"

while IFS='=' read -r name _; do
  case "$name" in HORIZON_*|WORKSPACES_DIR|MODELS_DIR|REPORTS_DIR|PIPELINE_CONFIG|DATA_DIR|COMPOSE_*) unset "$name" ;; esac
done < <(env)

QA_ROOT_COMPOSE="$QA_ROOT"
if command -v cygpath >/dev/null 2>&1; then QA_ROOT_COMPOSE="$(cygpath -m "$QA_ROOT")"; fi

# Compose receives only this run's values; default .env files and inherited HORIZON_* are ignored.
cat > "$ENV_FILE" <<EOF
HORIZON_BUILD_ID=$COMMIT
HORIZON_IMAGE_TAG=$IMAGE_TAG
HORIZON_API_PORT=0
HORIZON_PERSISTENT_QUEUE=1
HORIZON_ENV=development
HORIZON_COOKIE_SECURE=0
HORIZON_ALLOWED_HOSTS=localhost,127.0.0.1
HORIZON_ENFORCE_TRAINING_CONTEXT=1
HORIZON_MAX_WORKERS=1
HORIZON_MAX_QUEUE_LENGTH=100
HORIZON_NUMERIC_THREADS=1
HORIZON_MAX_LOG_BYTES=2097152
HORIZON_JOB_HISTORY_LIMIT=100
HORIZON_QUEUE_HISTORY_LIMIT=5000
HORIZON_JOB_TIMEOUT_SECONDS=300
HORIZON_MAX_ORGANIZATION_STORAGE_BYTES=67108864
HORIZON_MAX_UPLOAD_BYTES=16777216
HORIZON_MAX_UNZIPPED_ARCHIVE_BYTES=33554432
HORIZON_MAX_ARCHIVE_ENTRIES=1000
HORIZON_MAX_IMPORT_TEMP_BYTES=50331648
HORIZON_IMPORT_MEMORY_BYTES=2147483648
HORIZON_IMPORT_TIMEOUT_SECONDS=60
HORIZON_MAX_UPLOAD_PARTS=1000
HORIZON_MAX_FORM_FIELDS=100
HORIZON_API_CPUS=1
HORIZON_API_MEMORY=2g
HORIZON_API_PIDS=32
HORIZON_WORKER_CPUS=1
HORIZON_WORKER_MEMORY=2g
HORIZON_WORKER_PIDS=32
EOF

# Pick a loopback port, reserve it only while selecting, then ensure Compose resolved it.
PORT="$(py_run -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
py_run -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); s=p.read_text(encoding="utf-8").replace("HORIZON_API_PORT=0", "HORIZON_API_PORT="+sys.argv[2]); p.write_text(s,encoding="utf-8")' "$ENV_FILE" "$PORT"
cat > "$OVERRIDE" <<EOF
services:
  app:
    volumes:
      - type: bind
        source: "$QA_ROOT_COMPOSE/models"
        target: /app/models
        bind:
          create_host_path: false
      - type: bind
        source: "$QA_ROOT_COMPOSE/reports"
        target: /app/reports
        bind:
          create_host_path: false
      - type: bind
        source: "$QA_ROOT_COMPOSE/workspaces"
        target: /app/workspaces
        bind:
          create_host_path: false
  training-worker:
    volumes:
      - type: bind
        source: "$QA_ROOT_COMPOSE/models"
        target: /app/models
        bind:
          create_host_path: false
      - type: bind
        source: "$QA_ROOT_COMPOSE/reports"
        target: /app/reports
        bind:
          create_host_path: false
      - type: bind
        source: "$QA_ROOT_COMPOSE/workspaces"
        target: /app/workspaces
        bind:
          create_host_path: false
EOF
COMPOSE=(docker compose --env-file "$ENV_FILE" --project-name "$PROJECT" --profile training -f "$ROOT/docker-compose.yml" -f "$OVERRIDE")

CONFIG="$("${COMPOSE[@]}" config --format json 2>&1)" || {
  safe="$(printf '%s' "$CONFIG" | redact)"
  record_test "COMPOSE-01" "Resolve Compose profiles and isolated configuration" "docker compose config --format json" 0 "Valid config with training profile" "Compose config failed" 1 "$safe" "ÉCHEC"
  exit 1
}
if printf '%s' "$CONFIG" | env QA_IMAGE_TAG="$IMAGE_TAG" QA_BUILD_ID="$COMMIT" QA_ROOT_PATH="$QA_ROOT_COMPOSE" QA_PORT="$PORT" "${PYTHON_CMD[@]}" -c 'import json,os,sys; c=json.load(sys.stdin); tag=os.environ["QA_IMAGE_TAG"]; sha=os.environ["QA_BUILD_ID"]; root=os.environ["QA_ROOT_PATH"].replace(chr(92),"/").rstrip("/").lower(); s=c["services"]; assert all(x in s for x in ("app","training-worker","trainer")); assert s["app"]["image"]==s["training-worker"]["image"]=="horizon-runtime:"+tag; assert s["app"]["image"]!="horizon-runtime:local"; assert s["app"]["build"]["args"]["HORIZON_BUILD_ID"]==sha; assert len(s["app"]["ports"])==1 and s["app"]["ports"][0]["host_ip"]=="127.0.0.1" and str(s["app"]["ports"][0]["published"])==os.environ["QA_PORT"]; assert s["app"]["environment"]["HORIZON_PERSISTENT_QUEUE"]=="1" and s["training-worker"]["environment"]["HORIZON_PERSISTENT_QUEUE"]=="1" and s["trainer"]["environment"]["HORIZON_PERSISTENT_QUEUE"]=="0"; [(_ for _ in ()).throw(AssertionError((x,t))) if len([v for v in s[x]["volumes"] if v["target"]==t])!=1 or not [v for v in s[x]["volumes"] if v["target"]==t][0]["source"].replace(chr(92),"/").lower().startswith(root) else None for x in ("app","training-worker") for t in ("/app/models","/app/reports","/app/workspaces")]; [(_ for _ in ()).throw(AssertionError("missing resource limit")) if not s[x].get("mem_limit") or not s[x].get("pids_limit") or float(s[x].get("cpus",0))<=0 else None for x in ("app","training-worker")]; [(_ for _ in ()).throw(AssertionError(("missing hardening",x))) if s[x].get("user")!="1000:1000" or not s[x].get("read_only") or "ALL" not in s[x].get("cap_drop",[]) or "no-new-privileges:true" not in s[x].get("security_opt",[]) or not any(str(v).startswith("/tmp:") for v in s[x].get("tmpfs",[])) else None for x in ("app","training-worker")]; print("Compose profiles, QA image/SHA, isolated mounts, queue modes, resources and least-privilege policy validated")'; then
  record_test "COMPOSE-01" "Resolve Compose profile, isolate volumes/image, verify full SHA and resource limits" "docker compose --profile training config --format json" 0 "Fail-closed assertions pass before build/start" "Compose configuration validated" 0 "No real data path used" "VALIDÉ"
else
  FAILURE=1
  record_test "COMPOSE-01" "Resolve Compose profile and QA isolation" "docker compose config --format json + assertions" 0 "All isolation assertions pass" "One or more Compose assertions failed" 1 "Configuration withheld; no container started" "ÉCHEC"
  exit 1
fi

run_step "IMAGE-01" "Build unique QA image without replacing local image tags" "horizon-runtime:$IMAGE_TAG with OCI revision $COMMIT" "${COMPOSE[@]}" build app
run_step "IMAGE-02" "Verify image OCI revision" "$COMMIT" docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "horizon-runtime:$IMAGE_TAG"
COMPOSE_STARTED=1
run_step "CONTAINER-01" "Start isolated API and worker (trainer profile not run)" "app and training-worker started" "${COMPOSE[@]}" up --detach --no-build app training-worker
COMPOSE_STARTED=1

wait_healthy() {
  local service="$1" cid state deadline=$((SECONDS+300))
  while ((SECONDS < deadline)); do
    cid="$("${COMPOSE[@]}" ps -q "$service" 2>/dev/null || true)"
    if [[ -n "$cid" ]]; then
      state="$(docker inspect --format '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid" 2>/dev/null || true)"
      [[ "$state" == "running healthy" ]] && return 0
    fi
    sleep 2
  done
  return 1
}
for service in app training-worker; do
  if wait_healthy "$service"; then
    record_test "CONTAINER-02-$service" "Wait for $service healthcheck" "docker inspect health" 0 "running healthy" "running healthy" 0 "Healthcheck observed" "VALIDÉ"
  else
    save_diagnostic "compose state after $service health timeout" "${COMPOSE[@]}" ps -a
    save_diagnostic "logs after $service health timeout" "${COMPOSE[@]}" logs --no-color --tail 150 app training-worker
    record_test "CONTAINER-02-$service" "Wait for $service healthcheck" "docker inspect health" 300 "running healthy" "health deadline expired" 1 "Failure diagnostics retained before stop" "ÉCHEC"
    exit 1
  fi
done

API_JSON="$(env QA_PORT="$PORT" "${PYTHON_CMD[@]}" -c 'import json,urllib.request,os; print(json.dumps(json.load(urllib.request.urlopen("http://127.0.0.1:"+os.environ["QA_PORT"]+"/health/live",timeout=5))))')"
printf '%s' "$API_JSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x=={"status":"ok"}; print("Liveness contract: status only")'
record_test "API-01" "Public liveness contract" "GET /health/live" 0 "HTTP 200 and only status=ok" "$API_JSON" 0 "Public response is minimal" "VALIDÉ"
READY_JSON="$(env QA_PORT="$PORT" "${PYTHON_CMD[@]}" -c 'import json,urllib.request,os; print(json.dumps(json.load(urllib.request.urlopen("http://127.0.0.1:"+os.environ["QA_PORT"]+"/health/ready",timeout=5))))')"
printf '%s' "$READY_JSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x=={"status":"ready"}; print("Readiness contract: status only")'
record_test "API-02" "Public readiness contract" "GET /health/ready" 0 "HTTP 200, exactly {status: ready}; no worker/build metadata" "$READY_JSON" 0 "Detailed diagnostics remain internal" "VALIDÉ"

APP_CID="$("${COMPOSE[@]}" ps -q app)"
RUNTIME_CODE="import json; from src.workspace.resources import training_settings; from src.workspace.runtime import runtime_build_id; from src.workspace.jobs import persistent_queue; s=training_settings(); d=persistent_queue().dispatcher_status(expected_build_id=runtime_build_id()); print(json.dumps({'persistent_queue':s.persistent_queue,'dispatcher_ready':d.get('ready'),'artifact_consistent':d.get('artifact_consistent')}))"
INTERNAL_JSON="$("${COMPOSE[@]}" exec -T app python -c "$RUNTIME_CODE")"
printf '%s' "$INTERNAL_JSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x=={"persistent_queue":True,"dispatcher_ready":True,"artifact_consistent":True}; print("Private docker-exec dispatcher/build check: ready")'
record_test "RUNTIME-01" "Internal dispatcher/build compatibility" "docker compose exec app python -c <diagnostics>" 0 "Queue mode, dispatcher and artifacts consistent" "$INTERNAL_JSON" 0 "Internal docker exec; no public diagnostics route" "VALIDÉ"

for service in app training-worker; do
  cid="$("${COMPOSE[@]}" ps -q "$service")"
  uid="$(docker exec "$cid" python -c 'import os; print(str(os.getuid())+":"+str(os.getgid()))')"
  if [[ "$uid" == "1000:1000" ]]; then uid_status="VALIDÉ"; else uid_status="ÉCHEC"; fi
  record_test "DOCKER-UID-$service" "Effective fixed non-root UID/GID for $service" "docker exec python os.getuid/os.getgid" 0 "1000:1000" "$uid" 0 "No bind-mount ownership or permissions changed" "$uid_status"
  if [[ "$uid_status" != "VALIDÉ" ]]; then FAILURE=1; exit 1; fi
  if security_json="$(docker inspect --format '{{json .HostConfig}}' "$cid")" && printf '%s' "$security_json" | py_run -c 'import json,sys; h=json.load(sys.stdin); assert h.get("ReadonlyRootfs") is True; assert "ALL" in h.get("CapDrop",[]); assert "no-new-privileges:true" in h.get("SecurityOpt",[]); assert "/tmp" in h.get("Tmpfs",{}); print("read-only root, all capabilities dropped, no-new-privileges, /tmp tmpfs")'; then
    record_test "DOCKER-SECURITY-$service" "Runtime least-privilege policy for $service" "docker inspect HostConfig" 0 "Read-only root; CapDrop ALL; no-new-privileges; tmpfs /tmp" "Policy verified" 0 "Docker configuration evidence only; not Windows ACL verification" "VALIDÉ"
  else
    record_test "DOCKER-SECURITY-$service" "Runtime least-privilege policy for $service" "docker inspect HostConfig" 0 "Read-only root; CapDrop ALL; no-new-privileges; tmpfs /tmp" "Policy mismatch or inspect failed" 1 "No real data permissions changed" "ÉCHEC"
    FAILURE=1; exit 1
  fi
done

STORAGE_CODE="$(cat <<'PY'
import json, sqlite3, subprocess, sys, tempfile
from pathlib import Path
roots=[Path('/app/models'),Path('/app/reports'),Path('/app/workspaces')]
created=[]; db=Path('/app/workspaces/.horizon-qa-wal-probe.sqlite'); connection=None
try:
    for root in roots:
        path=root/'.horizon-qa-write-probe'
        with path.open('xb') as target: target.write(b'qa')
        created.append(path)
    with tempfile.NamedTemporaryFile(dir='/tmp') as target:
        target.write(b'qa'); target.flush()
    connection=sqlite3.connect(db)
    mode=connection.execute('PRAGMA journal_mode=WAL').fetchone()[0]
    connection.execute('CREATE TABLE probe(value INTEGER)'); connection.execute('INSERT INTO probe VALUES(1)'); connection.commit()
    wal=Path(str(db)+'-wal').is_file(); shm=Path(str(db)+'-shm').is_file()
    assert mode.lower()=='wal' and wal and shm
    child=subprocess.run([sys.executable,'-c','import os; assert os.getuid()==1000 and os.getgid()==1000'],check=True)
    print(json.dumps({'mounts_writable':True,'tmp_writable':True,'sqlite_wal':mode,'sqlite_wal_file':wal,'sqlite_shm_file':shm,'nonroot_child':child.returncode==0}))
finally:
    if connection is not None: connection.close()
    for path in created: path.unlink(missing_ok=True)
    for suffix in ('','-wal','-shm'): Path(str(db)+suffix).unlink(missing_ok=True)
PY
)"
if STORAGE_JSON="$(docker exec "$APP_CID" python -c "$STORAGE_CODE")" && printf '%s' "$STORAGE_JSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x["mounts_writable"] and x["tmp_writable"] and x["sqlite_wal"]=="wal" and x["sqlite_wal_file"] and x["sqlite_shm_file"] and x["nonroot_child"]; print("synthetic mounts, /tmp, SQLite WAL/SHM and non-root child passed")'; then
  record_test "DOCKER-STORAGE-01" "Synthetic mounts/tmpfs/SQLite WAL/SHM/non-root subprocess" "docker exec app python -c <probe>" 0 "Read/write smoke passes and removes only QA probe files" "$STORAGE_JSON" 0 "All touched paths are inside this isolated QA project" "VALIDÉ"
else
  record_test "DOCKER-STORAGE-01" "Synthetic mounts/tmpfs/SQLite WAL/SHM/non-root subprocess" "docker exec app python -c <probe>" 0 "Read/write smoke passes and removes only QA probe files" "Probe failed" 1 "No real data permissions changed" "ÉCHEC"
  FAILURE=1; exit 1
fi

MEMORY_CODE="$(cat <<'PY'
from pathlib import Path
import json
out = {}
for key, paths in {
    "current_bytes": ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    "peak_bytes": ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
}.items():
    for name in paths:
        try:
            out[key] = int(Path(name).read_text().strip())
            break
        except (FileNotFoundError, ValueError, PermissionError):
            continue
print(json.dumps(out))
PY
)"
MEMORY_JSON="$("${COMPOSE[@]}" exec -T app python -c "$MEMORY_CODE" 2>&1 || true)"
if printf '%s' "$MEMORY_JSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert "peak_bytes" in x'; then MEMORY_STATUS="VALIDÉ"; else MEMORY_STATUS="PARTIEL"; fi
record_test "RESOURCE-01" "Record API cgroup memory current/peak when available" "docker exec read cgroup memory counters" 0 "RSS/commit measurement labelled by cgroup interface" "$MEMORY_JSON" 0 "memory.peak is cgroup usage, not virtual address space" "$MEMORY_STATUS"

LIMITS_CODE="$(cat <<'PY'
import json
from pathlib import Path
out = {}
for key, name in (("memory_max", "memory.max"), ("pids_max", "pids.max"), ("cpu_max", "cpu.max"),
                  ("memory_peak", "memory.peak"), ("memory_current", "memory.current")):
    try:
        out[key] = Path("/sys/fs/cgroup", name).read_text().strip()
    except (FileNotFoundError, PermissionError, OSError):
        out[key] = None
print(json.dumps(out))
PY
)"
if [[ "$QA_E2E" == 1 ]]; then
  WRITE_CODE="$(cat <<'PY'
import json, os
r = {}
for p in ("/app/src/.qa-probe", "/app/configs/.qa-probe", "/.qa-probe", "/usr/local/.qa-probe"):
    try:
        open(p, "x").close(); os.remove(p); r[p] = "writable"
    except OSError as e:
        r[p] = type(e).__name__
print(json.dumps(r))
PY
)"
  WRITE_JSON="$("${COMPOSE[@]}" exec -T app python -c "$WRITE_CODE" 2>&1 || true)"
  if printf '%s' "$WRITE_JSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x and all(v!="writable" for v in x.values()); print("code and root filesystem refuse writes")'; then w_status="VALIDÉ"; else w_status="ÉCHEC"; FAILURE=1; fi
  record_test "WRITE-01" "Writes limited to mounted data and /tmp" "docker exec write probes outside mounts" 0 "Code, configuration and root filesystem not writable" "$WRITE_JSON" 0 "Mounted data and /tmp writability proven by DOCKER-STORAGE-01" "$w_status"

  # Recette HTTP complète (synthétique) contre les conteneurs : comptes créés DANS le conteneur API, scénarios
  # pilotés depuis l'hôte avec l'UID des conteneurs (le script lit et simule des pannes dans le volume QA).
  E2E_DIR="$REPORT_DIR/e2e-code"
  mkdir -p "$E2E_DIR/tests"
  cp -R "$ROOT/src" "$E2E_DIR/" && cp -R "$ROOT/tests/e2e" "$ROOT/tests/module03" "$E2E_DIR/tests/" && chmod -R a+rX "$E2E_DIR"
  CREDS_FILE="$REPORT_DIR/e2e-creds.json"
  if "${COMPOSE[@]}" exec -T -e HORIZON_RECETTE_CREDS=/tmp/qa-creds.json app python - prepare < "$ROOT/tests/e2e/http_recette.py" >/dev/null 2>>"$DIAGNOSTICS" \
     && "${COMPOSE[@]}" exec -T app cat /tmp/qa-creds.json > "$CREDS_FILE"; then
    chmod 0644 "$CREDS_FILE"
    "${COMPOSE[@]}" exec -T app python -c 'import os; os.remove("/tmp/qa-creds.json")' || true
    PYBIN="$(readlink -f "$(command -v "${PYTHON_CMD[0]}")")"
    start="$(date +%s)"
    if sudo -n -u '#1000' -g '#1000' env HOME=/tmp PYTHONDONTWRITEBYTECODE=1 WORKSPACES_DIR="$QA_ROOT/workspaces" \
         HORIZON_SECURITY_DB="$QA_ROOT/workspaces/.horizon-security.sqlite" HORIZON_RECETTE_CREDS="$CREDS_FILE" \
         bash -c 'cd "$1" && exec "$2" -X utf8 tests/e2e/http_recette.py run "$3"' _ "$E2E_DIR" "$PYBIN" "$PORT" \
         > "$REPORT_DIR/e2e-http.json" 2> "$REPORT_DIR/e2e-http.err"; then e2e_code=0; else e2e_code=$?; fi
    end="$(date +%s)"
    printf '\n### E2E stderr (tail, redacted)\n' >> "$DIAGNOSTICS"
    tail -c 6000 "$REPORT_DIR/e2e-http.err" 2>/dev/null | redact >> "$DIAGNOSTICS" || true
    rm -f "$REPORT_DIR/e2e-http.err"
    E2E_SUMMARY="$(py_run -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); bad=[c.get("name") or c.get("label") or str(c)[:80] for c in d.get("checks",[]) if not c.get("ok")]; print(json.dumps({"passed":d.get("passed"),"total":d.get("total"),"failed":bad[:20]},ensure_ascii=False))' "$REPORT_DIR/e2e-http.json" 2>&1 || printf '{"error":"recette output unreadable"}')"
    if printf '%s' "$E2E_SUMMARY" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x.get("total") and x["passed"]==x["total"]'; then e2e_status="VALIDÉ"; else e2e_status="PARTIEL"; FAILURE=1; fi
    record_test "E2E-01" "Synthetic HTTP recette against the containers (guided import, consent, real light training, forecasts, multi-organisation)" "tests/e2e/http_recette.py run" "$((end-start))" "All checks pass" "$E2E_SUMMARY" "$e2e_code" "Synthetic accounts and data in the QA volume only" "$e2e_status"
    rm -f "$CREDS_FILE"
  else
    record_test "E2E-01" "Synthetic HTTP recette against the containers" "http_recette.py prepare (in container)" 0 "Synthetic accounts created" "prepare failed" 1 "See diagnostics" "ÉCHEC"
    FAILURE=1
  fi

  for service in app training-worker; do
    LJSON="$("${COMPOSE[@]}" exec -T "$service" python -c "$LIMITS_CODE" 2>&1 || true)"
    if printf '%s' "$LJSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x["memory_max"] not in (None,"max") and x["pids_max"] not in (None,"max") and x["cpu_max"] and not x["cpu_max"].startswith("max")'; then l_status="VALIDÉ"; else l_status="PARTIEL"; fi
    record_test "LIMITS-$service" "Effective cgroup v2 limits and memory peak after the recette ($service)" "read /sys/fs/cgroup" 0 "memory.max, pids.max and cpu.max bounded" "$LJSON" 0 "cgroup counters of the container, not host RSS" "$l_status"
  done

  RESTORE_CODE="$(cat <<'PY'
import json
from pathlib import Path
from src.workspace import backup
b = backup.create_backup(Path("/app/workspaces"), Path("/tmp/qa-backup"))
v = backup.verify_backup(Path("/tmp/qa-backup"))
r = backup.restore_backup(Path("/tmp/qa-backup"), Path("/tmp/qa-restore"))
print(json.dumps({"backup": {k: b[k] for k in ("workspaces", "files", "bytes") if k in b}, "verify": v,
                  "restored_workspaces": len(r.get("workspaces", [])), "databases": r.get("databases")}, default=str))
PY
)"
  RJSON="$("${COMPOSE[@]}" exec -T app python -c "$RESTORE_CODE" 2>&1 || true)"
  if printf '%s' "$RJSON" | py_run -c 'import json,sys; x=json.load(sys.stdin); assert x["verify"]==[] and x["restored_workspaces"]>0'; then r_status="VALIDÉ"; else r_status="ÉCHEC"; FAILURE=1; fi
  record_test "RESTORE-01" "QA backup, verification and restore into a new directory inside the container" "backup.create_backup/verify_backup/restore_backup" 0 "Verified backup restored on another path" "$(printf '%s' "$RJSON" | tail -c 1500)" 0 "Synthetic QA data; restore target is new tmpfs directory" "$r_status"
  "${COMPOSE[@]}" exec -T app python -c 'import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ("/tmp/qa-backup", "/tmp/qa-restore")]' || true
fi

STATE_CODE="$(cat <<'PY'
import json
from pathlib import Path
root = Path("/app/workspaces")
print(json.dumps({"runs": len(list(root.glob("*/runs/*/run.json"))),
                  "models": len(list(root.glob("*/runs/*/*.pkl"))),
                  "versions": len(list(root.glob("*/datasets/dsv-*/manifest.json"))),
                  "spaces": len([p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")])}))
PY
)"
STATE_BEFORE="$("${COMPOSE[@]}" exec -T app python -c "$STATE_CODE" 2>&1 || true)"

if [[ "$QA_SKIP_PYTEST" == 1 ]]; then
  record_test "PYTEST-01" "Run full synthetic functional/security suite on the runner" "python tests/run_pytest_redacted.py -q" 0 "Suite executed by the CI test job" "delegated (HORIZON_QA_SKIP_PYTEST=1)" None "Not run here; proven only by the ci.yml test job on the same SHA" "DÉLÉGUÉ"
elif py_run -c 'import pytest' >/dev/null 2>&1; then
  HOST_WORKSPACES="$QA_ROOT/host-workspaces"
  PYTEST_CASE_REPORT="$REPORT_DIR/pytest-cases.json"
  mkdir -p "$HOST_WORKSPACES"
  if run_step "PYTEST-01" "Run full synthetic functional/security suite with credential redaction" "Full suite passes; synthetic DB/workspaces only" env WORKSPACES_DIR="$HOST_WORKSPACES" HORIZON_PYTEST_CASE_REPORT="$PYTEST_CASE_REPORT" HORIZON_PERSISTENT_QUEUE=0 HORIZON_WARMUP=0 HORIZON_NUMERIC_THREADS=1 HORIZON_IMPORT_TIMEOUT_SECONDS=60 HORIZON_IMPORT_MEMORY_BYTES=2147483648 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "${PYTHON_CMD[@]}" "$ROOT/tests/run_pytest_redacted.py" -o addopts= -q; then PYTEST_EXIT=0; else PYTEST_EXIT=$?; FAILURE=1; fi
  if [[ -f "$PYTEST_CASE_REPORT" ]]; then
    py_run -c 'import json,runpy,sys; r=runpy.run_path("tests/run_pytest_redacted.py"); p=json.load(open(sys.argv[1],encoding="utf-8")); f=open(sys.argv[2],"a",encoding="utf-8"); [f.write(json.dumps({**x,"id":r["redact_output"](x["id"]),"objective":r["redact_output"](x["objective"]),"command":r["redact_output"](x["command"]),"expected":r["redact_output"](x["expected"]),"actual":r["redact_output"](x["actual"]),"evidence":r["redact_output"](x["evidence"]),"status_code":{"VALIDÉ":"PASS","ÉCHEC":"FAIL","PARTIEL":"PARTIAL","NON EXÉCUTÉ":"NOT_RUN","BLOQUÉ":"BLOCKED"}[x["status"]]},ensure_ascii=False)+"\n") for x in p["results"]]; f.close()' "$PYTEST_CASE_REPORT" "$RECORDS"
  fi
  if ((PYTEST_EXIT != 0)); then exit 1; fi
else
  record_test "PYTEST-01" "Run full synthetic functional/security suite" "python tests/run_pytest_redacted.py -q" 0 "pytest available" "pytest not installed in selected interpreter" None "Docker runtime checks continue; suite not executed" "NON EXÉCUTÉ"
fi

if run_step "DOCKER-RESTART" "Restart isolated API and worker" "Both services become healthy again" "${COMPOSE[@]}" restart app training-worker; then :; else FAILURE=1; exit 1; fi
for service in app training-worker; do
  if wait_healthy "$service"; then record_test "DOCKER-RESTART-$service" "Post-restart health" "docker inspect health" 0 "running healthy" "running healthy" 0 "Restart path" "VALIDÉ"; else record_test "DOCKER-RESTART-$service" "Post-restart health" "docker inspect health" 300 "running healthy" "not healthy" 1 "Restart failure diagnostics collected by exit trap" "ÉCHEC"; exit 1; fi
done
STATE_AFTER="$("${COMPOSE[@]}" exec -T app python -c "$STATE_CODE" 2>&1 || true)"
if [[ -n "$STATE_BEFORE" && "$STATE_BEFORE" == "$STATE_AFTER" ]]; then p_status="VALIDÉ"; else p_status="ÉCHEC"; FAILURE=1; fi
record_test "PERSIST-01" "Spaces, versions, runs and models persist across restart" "count before/after docker compose restart" 0 "Identical counts" "before=$STATE_BEFORE after=$STATE_AFTER" 0 "Synthetic QA volume" "$p_status"

QA_BYTES="$(py_run -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); print(sum(x.stat().st_size for x in p.rglob("*") if x.is_file()))' "$QA_ROOT")"
record_test "TEMP-01" "Measure synthetic QA temporary storage" "sum file sizes under unique QA directory" 0 "Workspace and temporary files remain within this QA root" "$QA_BYTES bytes" 0 "No global temporary directory or project data scanned" "VALIDÉ"
printf '%s\n' 'Docker training validation completed; the EXIT handler will collect final evidence and stop only this QA project.'
