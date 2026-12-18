"""Benchmark reproductible de l'ingestion M03-L08 : parcours complet, du dépôt à la publication.

Usage (un palier ou un scénario par processus ; les paliers lourds ne sont JAMAIS lancés en parallèle) :

    python -X utf8 tests/performance/benchmark_ingestion.py e2e  --rows 100000 [--scenario csv] [--repeat 3]
    python -X utf8 tests/performance/benchmark_ingestion.py stages --rows 100000 [--scenario csv]
    python -X utf8 tests/performance/benchmark_ingestion.py suite [--rows 1000 10000 100000 500000] [--save NAME]

- `e2e` : API réelle (TestClient dans ce processus = processus PARENT de l'API), worker borné réel
  (processus ENFANT, Job Object Windows / RLIMIT POSIX, limites inchangées). Mesures :
  - pic de mémoire physique (RSS / working set) du parent : compteur exact de l'OS ;
  - pic RSS de l'enfant : `PeakWorkingSetSize` (Windows) ou `VmHWM` (Linux) de chaque descendant, lu toutes
    les 25 ms tant qu'il vit (le pic est cumulatif côté OS : seule la fin de vie, < 25 ms, peut échapper) ;
    si le worker publie lui-même son pic (`worker_peak_rss`, L08), c'est cette valeur exacte qui est retenue ;
  - somme parent + descendants observée au même instant (pic combiné) ; mémoire libre du système (min) ;
  - octets temporaires maximaux (racine des espaces + dossier temporaire du worker), taille stockée.
  Ce n'est PAS tracemalloc : aucune mesure tracemalloc n'est présentée comme un pic RSS.
- `stages` : même parcours DANS ce processus (le worker est appelé directement) pour obtenir le temps, le pic
  RSS, le nombre d'appels (lectures) et le volume matérialisé par étape. Pics par étape = working set
  échantillonné toutes les 10 ms pendant l'étape (approximation documentée), pic total = compteur exact.
- `suite` : enchaîne les paliers dans des processus séparés, seulement si la mémoire libre dépasse
  0,75 Gio + 2 × le pic du palier précédent (protection de la machine locale) ; sinon « non mesuré ».

Données : entreprise E (colonnes date, store, sku, qty ; Poisson 0,7), générées de façon vectorisée et
déterministe. Scénarios : `csv` (un gros CSV), `yearly` (fichiers annuels, assemblage), `zip` (mêmes fichiers
dans une archive), `xlsx` (classeur), `many_short` (beaucoup de séries, 30 jours), `few_long` (séries de 10 ans),
`incremental` (import initial, ajout, correction partielle, réimport identique), `late_anomaly` (anomalie dans
les dernières lignes), `over_limit` (au-delà de la limite de lignes : refus contrôlé attendu).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import secrets
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "tests" / "performance" / "results"
MIB = 1 << 20
SCENARIOS = ("csv", "yearly", "zip", "xlsx", "many_short", "few_long", "incremental", "late_anomaly",
             "over_limit", "guided", "guided_xlsx", "guided_zip", "guided_incremental")
GUIDED = {"guided": "csv", "guided_xlsx": "xlsx", "guided_zip": "zip", "guided_incremental": "csv"}
# `guided` (M03-L09) : même CSV que `csv`, par le parcours guidé /imports (dépôt, correspondance, contrôle sans
# publication, publication confirmée) : mesure le coût du contrôle préalable (double normalisation, D70).


# --------------------------------------------------------------------------------------------------------------
# Mesures système (sans dépendance : ctypes sous Windows, /proc sous Linux)
# --------------------------------------------------------------------------------------------------------------
if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    class _PE32(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_char * 260)]

    class _MSX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _k32.Process32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32)]
    _k32.Process32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32)]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]

    def _pmc(handle) -> Optional[_PMC]:
        counters = _PMC()
        counters.cb = ctypes.sizeof(_PMC)
        if not _psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters

    def self_memory() -> Dict[str, int]:
        c = _pmc(_k32.GetCurrentProcess())
        return {"rss": int(c.WorkingSetSize), "peak_rss": int(c.PeakWorkingSetSize),
                "private": int(c.PrivateUsage)}

    def descendants() -> Dict[int, Dict[str, int]]:
        snap = _k32.CreateToolhelp32Snapshot(0x2, 0)
        if not snap or snap == wintypes.HANDLE(-1).value:
            return {}
        parents: Dict[int, int] = {}
        try:
            entry = _PE32()
            entry.dwSize = ctypes.sizeof(_PE32)
            ok = _k32.Process32First(snap, ctypes.byref(entry))
            while ok:
                parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                ok = _k32.Process32Next(snap, ctypes.byref(entry))
        finally:
            _k32.CloseHandle(snap)
        mine, frontier = set(), {os.getpid()}
        while frontier:
            frontier = {pid for pid, parent in parents.items() if parent in frontier and pid not in mine}
            mine |= frontier
        out = {}
        for pid in mine:
            handle = _k32.OpenProcess(0x1000 | 0x0010, False, pid)   # QUERY_LIMITED_INFORMATION | VM_READ
            if not handle:
                continue
            try:
                c = _pmc(handle)
                if c is not None:
                    out[pid] = {"rss": int(c.WorkingSetSize), "peak_rss": int(c.PeakWorkingSetSize),
                                "private": int(c.PrivateUsage)}
            finally:
                _k32.CloseHandle(handle)
        return out

    def free_memory() -> int:
        status = _MSX()
        status.dwLength = ctypes.sizeof(_MSX)
        _k32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.ullAvailPhys)

    def total_memory() -> int:
        status = _MSX()
        status.dwLength = ctypes.sizeof(_MSX)
        _k32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.ullTotalPhys)
else:
    def _status(pid: Any) -> Dict[str, int]:
        values = {}
        with open(f"/proc/{pid}/status", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("VmRSS", "VmHWM", "RssAnon"):
                    values[key] = int(rest.split()[0]) * 1024
        return {"rss": values.get("VmRSS", 0), "peak_rss": values.get("VmHWM", 0),
                "private": values.get("RssAnon", 0)}

    def self_memory() -> Dict[str, int]:
        return _status("self")

    def descendants() -> Dict[int, Dict[str, int]]:
        children: Dict[int, List[int]] = {}
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    with open(f"/proc/{entry}/stat", encoding="ascii") as handle:
                        parent = int(handle.read().rsplit(")", 1)[1].split()[1])
                    children.setdefault(parent, []).append(int(entry))
                except (OSError, ValueError, IndexError):
                    continue
        out, frontier = {}, [os.getpid()]
        while frontier:
            pid = frontier.pop()
            for child in children.get(pid, []):
                with contextlib.suppress(OSError):
                    out[child] = _status(child)
                frontier.append(child)
        return out

    def _meminfo(key: str) -> int:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
        return 0

    def free_memory() -> int:
        return _meminfo("MemAvailable")

    def total_memory() -> int:
        return _meminfo("MemTotal")


def tree_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, name))
    return total


class Sampler:
    """Échantillonne le parent, ses descendants, la mémoire libre et l'espace temporaire."""

    def __init__(self, period: float, temp_roots: List[Path], children: bool = True):
        self.period, self.temp_roots, self.children = period, temp_roots, children
        self.child_peak: Dict[int, int] = {}
        self.combined_peak = 0
        self.self_sampled_peak = 0
        self.free_min = free_memory()
        self.temp_peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ticks = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            own = self_memory()["rss"]
            self.self_sampled_peak = max(self.self_sampled_peak, own)
            combined = own
            if self.children:
                for pid, mem in descendants().items():
                    self.child_peak[pid] = max(self.child_peak.get(pid, 0), mem["peak_rss"])
                    combined += mem["rss"]
            self.combined_peak = max(self.combined_peak, combined)
            self.free_min = min(self.free_min, free_memory())
            self._ticks += 1
            if self._ticks % 8 == 0:
                self.temp_peak = max(self.temp_peak, sum(tree_bytes(p) for p in self.temp_roots if p.exists()))
            self._stop.wait(self.period)

    def __enter__(self) -> "Sampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.temp_peak = max(self.temp_peak, sum(tree_bytes(p) for p in self.temp_roots if p.exists()))


# --------------------------------------------------------------------------------------------------------------
# Données synthétiques (entreprise E, vectorisée et déterministe)
# --------------------------------------------------------------------------------------------------------------
def _frame(n_series: int, n_days: int, start: str = "2021-01-01", seed: int = 105):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n_days).strftime("%Y-%m-%d").to_numpy()
    series = np.arange(n_series)
    stores = np.array([f"S{i % 25}" for i in series])
    skus = np.array([f"P{i:06d}" for i in series])          # zéros initiaux : identifiants textuels
    return pd.DataFrame({"date": np.tile(days, n_series), "store": np.repeat(stores, n_days),
                         "sku": np.repeat(skus, n_days),
                         "qty": rng.poisson(0.7, n_days * n_series).astype("int64")})


def _staggered(n_series: int, span: int = 180, length: int = 30, seed: int = 105):
    """Beaucoup de séries courtes : 30 jours chacune, débuts étalés sur 180 jours. La normalisation complète
    chaque série jusqu'à la fin du jeu (expansion importante : cas « séries temporelles qui s'étendent »)."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    starts = (np.arange(n_series) * 7) % (span - length)
    offsets = (starts[:, None] + np.arange(length)[None, :]).ravel()
    days = pd.date_range("2021-01-01", periods=span).strftime("%Y-%m-%d").to_numpy()
    series = np.repeat(np.arange(n_series), length)
    df = pd.DataFrame({"date": days[offsets], "store": np.array([f"S{i % 25}" for i in range(n_series)])[series],
                       "sku": np.array([f"P{i:06d}" for i in range(n_series)])[series],
                       "qty": rng.poisson(0.7, n_series * length).astype("int64")})
    df.loc[(series == 0) & (offsets == offsets.max()), "date"] = days[-1]     # le jeu couvre bien 180 jours
    df.loc[0, "date"] = days[0]
    return df.drop_duplicates(["date", "store", "sku"]).reset_index(drop=True)


PRODUCT_ROW_LIMIT = 1_000_000


def shape(scenario: str, rows: int):
    """(séries, jours) : arrondi au plus proche (comparable aux mesures de référence L08-A), sauf quand cela
    ferait passer un niveau autorisé au-dessus de la limite produit (1M demandé -> 1 000 100 lignes, refusé)."""
    days = {"many_short": 30, "few_long": 3650, "yearly": 3 * 365, "zip": 3 * 365}.get(scenario, 365)
    n_series = max(1, round(rows / days))
    if rows <= PRODUCT_ROW_LIMIT < n_series * days:
        n_series = max(1, rows // days)
    return n_series, days


def csv_bytes(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def xlsx_bytes(df) -> bytes:
    from openpyxl import Workbook
    book = Workbook(write_only=True)
    sheet = book.create_sheet("Ventes")
    sheet.append(list(df.columns))
    for row in df.itertuples(index=False):
        sheet.append([row.date, row.store, row.sku, int(row.qty)])
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def deposit(scenario: str, rows: int) -> Dict[str, Any]:
    """Fichiers du dépôt + attendus calculés ici (jamais par le moteur)."""
    n_series, n_days = shape(scenario, rows)
    df = _staggered(n_series) if scenario == "many_short" else _frame(n_series, n_days)
    expected = {"rows": int(len(df)), "series": int(n_series), "qty_total": int(df["qty"].sum())}
    if scenario in ("yearly", "zip"):
        years = df["date"].str[:4]
        parts = [(f"ventes_{y}.csv", csv_bytes(df[years == y])) for y in sorted(years.unique())]
        if scenario == "zip":
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for name, data in parts:
                    archive.writestr(name, data)
            return {"files": [("ventes.zip", buffer.getvalue(), "application/zip")], "expected": expected, "df": df}
        return {"files": [(name, data, "text/csv") for name, data in parts], "expected": expected, "df": df}
    if scenario == "xlsx":
        return {"files": [("ventes.xlsx", xlsx_bytes(df),
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")],
                "expected": expected, "df": df}
    if scenario == "late_anomaly":
        df = df.copy()
        df.loc[df.index[-3:], "date"] = "32/13/2021"            # dates illisibles dans le DERNIER bloc
        expected["unreadable_dates"] = 3
    return {"files": [("ventes.csv", csv_bytes(df), "text/csv")], "expected": expected, "df": df}


# --------------------------------------------------------------------------------------------------------------
# Environnement isolé et client authentifié
# --------------------------------------------------------------------------------------------------------------
def isolated_env(tmp: Path) -> None:
    os.environ.update({
        "WORKSPACES_DIR": str(tmp / "ws"), "HORIZON_SECURITY_DB": str(tmp / "ws" / ".horizon-security.sqlite"),
        "PIPELINE_CONFIG": str(tmp / "pipeline.yaml"), "HORIZON_ENV": "test", "HORIZON_COOKIE_SECURE": "0",
        "HORIZON_WARMUP": "0", "HORIZON_ENFORCE_TRAINING_CONTEXT": "0",
    })


def client_and_space(name: str):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    auth.initialize_database()
    password = secrets.token_urlsafe(24)
    user = auth.create_initial_platform_admin("bench@example.invalid", "Benchmark", password)
    org = auth.create_organization("Benchmark L08")
    auth.add_membership(user, org, "org_admin")
    client = TestClient(app)
    r = client.post("/api/auth/login", json={"email": "bench@example.invalid", "password": password})
    assert r.status_code == 200, r.text
    client.headers.update({"X-CSRF-Token": client.cookies.get("horizon_csrf")})
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return client, r.json()["id"], org


def upload(client, sid: str, files) -> Any:
    key = "files" if len(files) > 1 else "file"
    payload = [(key, (n, d, m)) for n, d, m in files]
    return client.post(f"/api/spaces/{sid}/upload", files=payload)


def import_body(response_json: Dict[str, Any], **extra) -> Dict[str, Any]:
    return {"upload_id": response_json["upload_id"], "mapping": response_json["mapping"],
            "missing_days": "zero", "holidays": "none", **extra}


def active_totals(sid: str) -> Optional[Dict[str, Any]]:
    """Totaux métier de la table active (lignes, séries, quantité), relus depuis le stockage."""
    import pandas as pd
    from src.workspace.store import get_workspace
    from src.workspace import ingest as ingest_module
    _current, table, _choices = ingest_module._active_table(get_workspace(sid))
    if table is None:
        return None
    return {"rows": int(len(table)), "series": int(table[["store_id", "product_id"]].drop_duplicates().shape[0]),
            "qty_total": int(round(float(pd.to_numeric(table["quantity"], errors="coerce").fillna(0).sum())))}


def active_fingerprint(sid: str) -> Optional[str]:
    """Empreinte canonique de la table active, recalculée depuis le stockage (indépendante de l'import)."""
    from src.workspace.store import get_workspace
    from src.workspace import ingest as ingest_module
    from src.ingestion.ids import canonical_fingerprint
    _current, table, _choices = ingest_module._active_table(get_workspace(sid))
    return None if table is None else canonical_fingerprint(table)


# --------------------------------------------------------------------------------------------------------------
# Parcours mesurés
# --------------------------------------------------------------------------------------------------------------
_CLIENT: Dict[str, Any] = {}


def _worker_metrics() -> Any:
    return getattr(sys.modules.get("src.workspace.import_limits"), "WORKER_METRICS", None)


def _timed(label: str, steps: List[Dict[str, Any]], call: Callable[[], Any]) -> Any:
    """Étape mesurée : durée vue par le client ; durée et pic propres au worker (rapportés par lui) ; attente
    dans la file et durée de traitement (tickets de la file, si l'API les expose)."""
    metrics = _worker_metrics()
    if metrics is not None:
        metrics.clear()
    t0 = time.perf_counter()
    response = call()
    step: Dict[str, Any] = {"step": label, "seconds": round(time.perf_counter() - t0, 3),
                            "status": getattr(response, "status_code", None)}
    if metrics:
        step["worker_seconds"] = round(sum((m.get("seconds") or 0) for m in metrics), 3)
        step["worker_peak_rss_mib"] = round(max((m.get("peak_rss") or 0) for m in metrics) / MIB, 1)
        step["workers"] = len(metrics)
    client = _CLIENT.get("client")
    if client is not None:
        try:
            tickets = client.get("/api/imports/queue").json().get("tickets") or []
            latest = next((t for t in tickets if t.get("workspace") == _CLIENT.get("sid")), None)
            if latest:
                step["queue_wait_s"], step["queue_run_s"] = latest.get("wait_seconds"), latest.get("run_seconds")
        except Exception:                                   # API antérieure à la file (référence L07)
            pass
    steps.append(step)
    return response


def _guided(client, sid: str, files, label: str, steps: List[Dict[str, Any]], out: Dict[str, Any],
            mode: Optional[str] = None) -> Dict[str, Any]:
    """Parcours guidé (M03-L09/L10) : dépôt, correspondance, contrôle SANS publication, publication du plan."""
    from src.workspace import versions as versions_module
    from src.workspace.store import get_workspace
    base = f"/api/spaces/{sid}/imports"
    multipart = [("files", (n, d, m)) for n, d, m in files] if len(files) > 1 else {"file": files[0]}
    before = versions_module.read_current(get_workspace(sid).path)
    d = _timed(f"{label}deposit", steps, lambda: client.post(base, files=multipart))
    assert d.status_code == 201, d.text[:800]
    imp, view = d.json()["import"], d.json()["upload"]
    m = _timed(f"{label}mapping", steps, lambda: client.post(f"{base}/{imp['id']}/mapping", json={
        "mapping": view["mapping"], "revision": imp["revision"]}))
    assert m.status_code == 200, m.text[:800]
    body = {"missing_days": "zero", "holidays": "none", "revision": m.json()["import"]["revision"]}
    c = _timed(f"{label}check", steps, lambda: client.post(f"{base}/{imp['id']}/check", json=body))
    assert c.status_code == 200, c.text[:800]
    if mode and c.json()["check"].get("status") == "decisions_required":
        body.update(mode=mode, revision=c.json()["import"]["revision"])
        c = _timed(f"{label}check_decided", steps, lambda: client.post(f"{base}/{imp['id']}/check", json=body))
        assert c.status_code == 200, c.text[:800]
    chk = c.json()["check"]
    after_check = versions_module.read_current(get_workspace(sid).path)
    assert after_check == before, "le contrôle a modifié la version publiée"
    out.setdefault("published_by_check", []).append(after_check != before)
    if chk.get("would") == "unchanged":
        p = _timed(f"{label}publish", steps, lambda: client.post(f"{base}/{imp['id']}/publish", json={
            "plan": chk.get("plan"), "confirm": True, "revision": c.json()["import"]["revision"]}))
    else:
        assert chk["status"] == "ready", c.text[:800]
        p = _timed(f"{label}publish", steps, lambda: client.post(f"{base}/{imp['id']}/publish", json={
            "plan": chk["plan"], "confirm": True, "revision": c.json()["import"]["revision"]}))
    assert p.status_code == 200, p.text[:800]
    return p.json()


def run_flow(scenario: str, rows: int, client, sid: str) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = []
    built = deposit("csv" if scenario == "incremental" else GUIDED.get(scenario, scenario), rows)
    out: Dict[str, Any] = {"expected": built["expected"], "steps": steps,
                           "input_bytes": sum(len(d) for _, d, _ in built["files"])}
    if scenario == "incremental":
        import pandas as pd
        df = built["df"]
        cut = sorted(df["date"].unique())[300]
        base, nxt = df[df["date"] < cut], df[df["date"] >= cut]
        store = df["store"].iloc[0]
        month = df["date"].str[:7] == "2021-08"
        fix = df[month & (df["store"] == store)].assign(qty=lambda d: d["qty"] + 1)
        corrected = df.copy()
        corrected.loc[fix.index, "qty"] = fix["qty"]
        plan = [("initial", base, {}), ("append", nxt, {}), ("correction", fix, "correction"),
                ("identical_reimport", corrected.sample(frac=1, random_state=3), {})]
        outcomes = []
        for label, part, extra in plan:
            up = _timed(f"{label}.upload", steps, lambda: upload(client, sid, [(f"{label}.csv", csv_bytes(part),
                                                                                "text/csv")]))
            assert up.status_code == 200, up.text[:500]
            body = import_body(up.json())
            r = _timed(f"{label}.import", steps, lambda: client.post(f"/api/spaces/{sid}/import", json=body))
            if extra == "correction":
                assert r.status_code == 409, r.text[:500]
                d = r.json()["detail"]
                body.update(mode="correction", confirm=True, plan=d["plan"], correction=d["proposed_scope"])
                r = _timed(f"{label}.import_confirmed", steps,
                           lambda: client.post(f"/api/spaces/{sid}/import", json=body))
            assert r.status_code == 200, r.text[:500]
            outcomes.append(r.json().get("outcome") if label != "append" and label != "correction"
                            else r.json().get("mode"))
        out["outcomes"] = outcomes
        out["expected"]["qty_total_final"] = int(pd.to_numeric(corrected["qty"]).sum())
        return out
    if scenario == "guided_incremental":
        import pandas as pd
        df = built["df"]
        cut = sorted(df["date"].unique())[300]
        store = df["store"].iloc[0]
        month = df["date"].str[:7] == "2021-08"
        fix = df[month & (df["store"] == store)].assign(qty=lambda d: d["qty"] + 1)
        corrected = df.copy()
        corrected.loc[fix.index, "qty"] = fix["qty"]
        plan = [("initial", df[df["date"] < cut], None), ("append", df[df["date"] >= cut], None),
                ("correction", fix, "correction"), ("identical_reimport", corrected.sample(frac=1, random_state=3), None)]
        outcomes = []
        for label, part, mode in plan:
            res = _guided(client, sid, [(f"{label}.csv", csv_bytes(part), "text/csv")], f"{label}.", steps, out, mode)
            outcomes.append(res["result"]["mode"] if label in ("append", "correction") else res["result"]["outcome"])
        out["outcomes"] = outcomes
        out["expected"]["qty_total_final"] = int(pd.to_numeric(corrected["qty"]).sum())
        return out
    if scenario in ("guided_xlsx", "guided_zip"):
        res = _guided(client, sid, built["files"], "", steps, out)
        out["outcomes"] = [res["result"]["outcome"]]
        return out
    if scenario == "guided":
        base = f"/api/spaces/{sid}/imports"
        name, data, mime = built["files"][0]
        d = _timed("deposit", steps, lambda: client.post(base, files={"file": (name, data, mime)}))
        assert d.status_code == 201, d.text[:800]
        imp, view = d.json()["import"], d.json()["upload"]
        m = _timed("mapping", steps, lambda: client.post(f"{base}/{imp['id']}/mapping", json={
            "mapping": view["mapping"], "revision": imp["revision"]}))
        assert m.status_code == 200, m.text[:800]
        c = _timed("check", steps, lambda: client.post(f"{base}/{imp['id']}/check", json={
            "missing_days": "zero", "holidays": "none", "revision": m.json()["import"]["revision"]}))
        assert c.status_code == 200 and c.json()["check"]["status"] == "ready", c.text[:800]
        from src.workspace import versions as versions_module
        from src.workspace.store import get_workspace
        out["published_after_check"] = versions_module.read_current(get_workspace(sid).path)   # doit rester None
        assert out["published_after_check"] is None, "le contrôle a publié une version"
        p = _timed("publish", steps, lambda: client.post(f"{base}/{imp['id']}/publish", json={
            "plan": c.json()["check"]["plan"], "confirm": True, "revision": c.json()["import"]["revision"]}))
        assert p.status_code == 200, p.text[:800]
        out["outcomes"] = [p.json()["result"]["outcome"]]
        return out
    up = _timed("upload", steps, lambda: upload(client, sid, built["files"]))
    if scenario == "over_limit":
        out["refusal"] = {"status": up.status_code, "detail": str(up.json().get("detail"))[:300]}
        return out
    assert up.status_code == 200, up.text[:800]
    body = import_body(up.json())
    r = _timed("import", steps, lambda: client.post(f"/api/spaces/{sid}/import", json=body))
    if scenario == "late_anomaly":
        out["late_anomaly"] = {"status": r.status_code,
                               "detail_code": (r.json().get("detail") or {}).get("code")
                               if isinstance(r.json().get("detail"), dict) else str(r.json().get("detail"))[:200]}
        return out
    assert r.status_code == 200, r.text[:800]
    out["outcomes"] = [r.json().get("outcome")]
    return out


def e2e_once(scenario: str, rows: int) -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="horizon-bench-l08-"))
    isolated_env(tmp)
    try:
        import logging
        logging.disable(logging.WARNING)
        client, sid, _org = client_and_space(f"Bench {scenario} {rows}")
        _CLIENT.update(client=client, sid=sid)
        before = free_memory()
        t0 = time.perf_counter()
        with Sampler(0.025, [tmp / "ws"]) as sampler:
            flow = run_flow(scenario, rows, client, sid)
        wall = time.perf_counter() - t0
        from src.workspace.store import get_workspace
        ws = get_workspace(sid)
        fingerprint = active_fingerprint(sid) if scenario not in ("over_limit", "late_anomaly") else None
        totals = active_totals(sid) if fingerprint else None
        expected = flow.get("expected") or {}
        totals_ok = None
        if totals is not None:                  # quantité et séries exactes ; lignes : jours complétés par zéro
            totals_ok = (totals["qty_total"] == expected.get("qty_total_final", expected.get("qty_total"))
                         and totals["series"] == expected.get("series"))
        worker_peak = max(sampler.child_peak.values(), default=0)
        reported = getattr(sys.modules.get("src.workspace.import_limits"), "WORKER_METRICS", None)
        exact = max(((m.get("peak_rss") or 0) for m in (reported or [])), default=0)
        return {
            "scenario": scenario, "rows": rows, **flow, "wall_s": round(wall, 2),
            "rows_per_s": round(rows / wall) if wall else None,
            "parent_peak_rss_mib": round(self_memory()["peak_rss"] / MIB, 1),
            "worker_peak_rss_mib": round((exact or worker_peak) / MIB, 1),
            "worker_peak_source": "worker" if exact else "échantillonnage 25 ms (PeakWorkingSetSize/VmHWM)",
            "workers_seen": len(sampler.child_peak),
            "combined_peak_mib": round(sampler.combined_peak / MIB, 1),
            "free_before_gib": round(before / 2**30, 2), "free_min_gib": round(sampler.free_min / 2**30, 2),
            "free_after_gib": round(free_memory() / 2**30, 2),
            "temp_peak_mib": round(sampler.temp_peak / MIB, 1),
            "stored_mib": round(tree_bytes(ws.path) / MIB, 2),
            "datasets_mib": round(tree_bytes(ws.path / "datasets") / MIB, 2),
            "cells": rows * 4, "canonical_fingerprint": fingerprint,
            "active_totals": totals, "totals_ok": totals_ok,
        }
    finally:
        import shutil
        import gc
        gc.collect()

        def writable(function, path, _exc):          # blobs `raw/` en lecture seule (L06) : rendus effaçables
            os.chmod(path, 0o600)
            function(path)
        shutil.rmtree(tmp, onexc=writable) if sys.version_info >= (3, 12) else shutil.rmtree(tmp, onerror=writable)
        if tmp.exists():
            print(json.dumps({"warning": f"dossier temporaire non effacé : {tmp.name}"}), file=sys.stderr)


# --------------------------------------------------------------------------------------------------------------
# Profil par étape (même parcours, dans ce processus)
# --------------------------------------------------------------------------------------------------------------
STAGE_TARGETS = [
    ("src.ingestion.encoding", "detect"), ("src.ingestion.reader", "scan_csv"),
    ("src.ingestion.reader", "read_with_profile"), ("src.ingestion.reader", "iter_batches"),
    ("src.ingestion.reader", "check_unchanged"), ("src.ingestion.reader", "file_sha256"),
    ("src.serve.web", "_preview_csv"), ("src.serve.web", "_propose_for_upload"),
    ("src.serve.web", "_read_for_import"), ("src.serve.web", "_run_assembly"),
    ("src.serve.web", "_import_sources"),
    ("src.workspace.ingest", "normalize"), ("src.workspace.ingest", "_active_table"),
    ("src.workspace.ingest", "_first_sales"), ("src.workspace.ingest", "_stage_version"),
    ("src.workspace.ingest", "import_sources"), ("src.workspace.ingest", "validate_frame"),
    ("src.workspace.ingest", "quality_report"), ("src.workspace.ingest", "verify_checksums"),
    ("src.ingestion.delta", "compare"), ("src.ingestion.delta", "apply"), ("src.ingestion.delta", "summary"),
    ("src.ingestion.delta", "fingerprints"), ("src.ingestion.ids", "canonical_fingerprint"),
    ("src.workspace.ingest", "canonical_fingerprint"),
    ("src.workspace.publish", "ImportTransaction.publish"),
]


class StageProfiler:
    def __init__(self) -> None:
        self.stats: Dict[str, Dict[str, Any]] = {}
        self.depth = 0
        self._current_peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._current_peak = max(self._current_peak, self_memory()["rss"])
            self._stop.wait(0.01)

    def wrap(self, label: str, function: Callable) -> Callable:
        profiler = self

        def wrapper(*args, **kwargs):
            before = self_memory()["rss"]
            saved, profiler._current_peak = profiler._current_peak, before
            t0 = time.perf_counter()
            try:
                result = function(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - t0
                peak = max(profiler._current_peak, self_memory()["rss"])
                entry = profiler.stats.setdefault(label, {"calls": 0, "seconds": 0.0, "peak_rss_mib": 0.0,
                                                          "rss_increase_mib": 0.0, "materialized_mib": 0.0})
                entry["calls"] += 1
                entry["seconds"] += elapsed
                entry["peak_rss_mib"] = max(entry["peak_rss_mib"], peak / MIB)
                entry["rss_increase_mib"] = max(entry["rss_increase_mib"], (peak - before) / MIB)
                profiler._current_peak = max(saved, peak)
            entry["materialized_mib"] = max(entry["materialized_mib"], _deep_size(result) / MIB)
            return result
        return wrapper

    def install(self) -> None:
        import importlib
        for module_name, attribute in STAGE_TARGETS:
            module = importlib.import_module(module_name)
            owner, name = module, attribute
            if "." in attribute:
                cls, name = attribute.split(".")
                owner = getattr(module, cls)
            original = getattr(owner, name, None)
            if original is None:
                continue
            setattr(owner, name, self.wrap(f"{module_name.rsplit('.', 1)[-1]}.{attribute}", original))
        self._thread.start()

    def close(self) -> Dict[str, Any]:
        self._stop.set()
        self._thread.join()
        return {k: {**v, "seconds": round(v["seconds"], 3), "peak_rss_mib": round(v["peak_rss_mib"], 1),
                    "rss_increase_mib": round(v["rss_increase_mib"], 1),
                    "materialized_mib": round(v["materialized_mib"], 1)} for k, v in self.stats.items()}


def _deep_size(value: Any) -> int:
    try:
        import pandas as pd
        if isinstance(value, pd.DataFrame):
            return int(value.memory_usage(deep=True).sum())
        if isinstance(value, tuple):
            return sum(_deep_size(v) for v in value[:4])
    except Exception:  # noqa: BLE001 — mesure auxiliaire seulement
        return 0
    return 0


def stages_once(scenario: str, rows: int) -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="horizon-bench-l08-stages-"))
    isolated_env(tmp)
    try:
        import logging
        logging.disable(logging.WARNING)
        from src.serve import web
        from src.workspace import import_worker

        def inline(operation, payload, **_kwargs):          # même code que le worker, dans ce processus
            from src.workspace.import_limits import ImportWorkerFailure
            try:
                return json.loads(json.dumps(import_worker.dispatch(operation, payload), default=str,
                                             ensure_ascii=False))
            except ImportWorkerFailure as exc:
                from fastapi import HTTPException
                raise HTTPException(exc.status_code, exc.detail) from exc

        web._bounded_import = inline
        profiler = StageProfiler()
        profiler.install()
        client, sid, _org = client_and_space(f"Stages {scenario} {rows}")
        t0 = time.perf_counter()
        flow = run_flow(scenario, rows, client, sid)
        wall = time.perf_counter() - t0
        stages = profiler.close()
        return {"scenario": scenario, "rows": rows, "wall_s": round(wall, 2), "steps": flow["steps"],
                "process_peak_rss_mib": round(self_memory()["peak_rss"] / MIB, 1), "stages": stages,
                "note": "pics par étape échantillonnés toutes les 10 ms ; appels imbriqués comptés dans chaque "
                        "étape englobante"}
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------------------
def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def machine() -> Dict[str, Any]:
    import numpy
    import pandas
    return {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(), "ram_total_gib": round(total_memory() / 2**30, 1),
            "python": sys.version.split()[0], "pandas": pandas.__version__, "numpy": numpy.__version__}


def child(kind: str, scenario: str, rows: int) -> Dict[str, Any]:
    proc = subprocess.run([sys.executable, "-X", "utf8", __file__, kind, "--rows", str(rows), "--scenario",
                           scenario, "--inner"], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=ROOT)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode or not lines:
        return {"scenario": scenario, "rows": rows, "status": "échec",
                "error": (proc.stderr or proc.stdout).strip().splitlines()[-6:]}
    return {"status": "mesuré", **json.loads(lines[-1])}


def summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in runs if r.get("status") == "mesuré"]
    if not ok:
        return runs[-1]
    keys = ("wall_s", "worker_peak_rss_mib", "parent_peak_rss_mib", "combined_peak_mib", "temp_peak_mib")
    summary = dict(ok[-1])
    summary["repeats"] = len(ok)
    for key in keys:
        values = [r[key] for r in ok if isinstance(r.get(key), (int, float))]
        if values:
            summary[key] = round(statistics.median(values), 2)
            summary[key + "_worst"] = max(values)
    fingerprints = {r.get("canonical_fingerprint") for r in ok}
    summary["fingerprint_stable"] = len(fingerprints) == 1
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("e2e", "stages", "suite"))
    parser.add_argument("--rows", type=int, nargs="+", default=[1000, 10_000, 100_000, 500_000])
    parser.add_argument("--scenario", nargs="+", default=["csv"], choices=SCENARIOS)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--save", default=None, help="nom du fichier JSON dans tests/performance/results")
    parser.add_argument("--inner", action="store_true")
    args = parser.parse_args()
    if args.inner:
        function = e2e_once if args.kind == "e2e" else stages_once
        print(json.dumps(function(args.scenario[0], args.rows[0]), ensure_ascii=False))
        return
    kind = "e2e" if args.kind == "suite" else args.kind
    results: List[Dict[str, Any]] = []
    for scenario in args.scenario:
        previous_peak = 0.0
        for rows in args.rows:
            runs = []
            for _ in range(max(1, args.repeat)):
                free = free_memory()
                needed = (768 << 20) + int(2 * previous_peak * MIB)
                if free < needed:
                    runs.append({"scenario": scenario, "rows": rows, "status": "non mesuré",
                                 "reason": f"mémoire libre {free / 2**30:.2f} Gio < {needed / 2**30:.2f} Gio"})
                    break
                runs.append(child(kind, scenario, rows))
                if runs[-1].get("status") != "mesuré":
                    break
            result = summarize(runs) if kind == "e2e" else runs[-1]
            previous_peak = max(previous_peak, float(result.get("worker_peak_rss_mib_worst")
                                                     or result.get("worker_peak_rss_mib")
                                                     or result.get("process_peak_rss_mib") or 0))
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    doc = {"sha": git_sha(), "kind": kind, "machine": machine(),
           "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results}
    if args.save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{args.save}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    digest = hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()[:12]
    print(json.dumps({"saved": args.save, "results_digest": digest}), flush=True)


if __name__ == "__main__":
    main()
