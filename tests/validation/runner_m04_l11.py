"""Runner de la validation finale du module 04 (préparé en L10, exécuté UNE seule fois en L11 sur autorisation).

Protocole : `docs/module_04/PROTOCOLE_L11.md` ; critères gelés : `docs/module_04/PLAN_VALIDATION.md` §4 (D-M04-24).

Pour chaque entreprise (« long », « court ») et chaque graine de données, un sous-processus à la fois :

- **M04** (code courant) : `run_training` puis `evaluate_test` du vrai pipeline, sur un espace synthétique isolé,
  avec la configuration livrée (`configs/pipeline.yaml`), graines d'apprentissage 42 et 7 (critère 6) ;
- **L00** (code `3b1f1b7` extrait par `git archive`, sa propre configuration) : `run_training` de L00 (sa règle de
  sélection), puis le test rejoué par le modèle retenu **sans plan** (`ProductionDefaults` de L00 : dernier prix
  connu, aucune promotion), quantiles 10/50/90 de ses propres tables ;
- baselines `naive`, `seasonal_naive`, `weekday_mean` : prévisions de test du pipeline M04.

Analyse : population commune (série × origine × h, h 1-7, vérité et prévision connues pour tous les moteurs),
métriques par graine puis moyenne des graines, effectifs minimaux, verdict automatique par critère, JSON strict.

    # essai technique sur les données de DÉVELOPPEMENT (seul usage autorisé avant L11)
    python -X utf8 tests/validation/runner_m04_l11.py --jeu dev --work %TEMP%/horizon-qa-l10-runner --out f.json

    # L11 uniquement, après autorisation écrite du propriétaire (refusé sinon ; jamais rejoué)
    set HORIZON_M04_L11_AUTORISE=1
    python -X utf8 tests/validation/runner_m04_l11.py --jeu final --autorisation "<référence>" --work … --out …

Jeu final : ce script ne contient ni ne calcule ses graines ; il les demande à `m04_synth.sealed_seeds`, qui refuse
sans autorisation. Avant la première génération, le sceau `docs/module_04/benchmark/l11_ouverture.json` est écrit :
s'il existe déjà, le runner refuse (aucun rejeu du jeu final, résultat publié tel quel, D-M04-24).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
PERF = ROOT / "tests" / "performance"
L00_COMMIT = "3b1f1b7"
SEAL = ROOT / "docs" / "module_04" / "benchmark" / "l11_ouverture.json"
AUTH_ENV = "HORIZON_M04_L11_AUTORISE"
COMPANIES = {"long": {"days": 730, "series_per_profile": 4, "short": False},
             "court": {"days": 160, "series_per_profile": 4, "short": True}}
DEV_OFFSET = {"long": 0, "court": 1}          # mêmes entreprises de développement que les bancs L06-L09
TRAINING_SEEDS = (42, 7)
BASELINES = ("naive", "seasonal_naive", "weekday_mean")
HORIZONS_OFFERED = ("7", "14", "28", "90")
# Seuils GELÉS (PLAN_VALIDATION.md §4 et §4.2) : recopiés, jamais modifiés ici.
MIN_ORIGINS, MIN_ROWS, MIN_WEEKS, MIN_COVERAGE_ROWS = 4, 28, 4, 200
PROFILE_TOLERANCE = 1.05
BIAS_GLOBAL, BIAS_PROFILE = 0.05, 0.15
COVERAGE_80 = (0.75, 0.85)
COVERAGE_95_MIN = 0.90
STABILITY_MAX = 0.05
TIME_FACTOR, RSS_MAX_MIB = 2.0, 1024.0
MIN_FREE_GIB = 2.0


# --------------------------------------------------------------------------------------------- ressources
def _peak_rss_mib() -> Optional[float]:
    """Pic de mémoire du processus courant (Windows : PeakWorkingSetSize ; ailleurs : ru_maxrss)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = wintypes.HANDLE
            gpmi = ctypes.windll.psapi.GetProcessMemoryInfo
            # argtypes obligatoires : sans eux, le pseudo-handle (-1) déborde et la mesure échoue (essai L10)
            gpmi.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            gpmi.restype = wintypes.BOOL
            if not gpmi(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return None
            return round(c.PeakWorkingSetSize / 2 ** 20, 1)
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:                                   # noqa: BLE001 — mesure indisponible : « non mesuré »
        return None


def _pmc_mib(pid: int) -> Optional[Dict[str, float]]:
    """Mémoire d'un autre processus (Windows : working set courant et pic ; Linux : VmRSS / VmHWM)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                            ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]
            k = ctypes.windll.kernel32
            k.OpenProcess.restype = wintypes.HANDLE
            k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            h = k.OpenProcess(0x1000 | 0x0010, False, int(pid))      # QUERY_LIMITED_INFORMATION | VM_READ
            if not h:
                return None
            try:
                c = PMC()
                c.cb = ctypes.sizeof(PMC)
                g = ctypes.windll.psapi.GetProcessMemoryInfo
                g.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
                g.restype = wintypes.BOOL
                if not g(h, ctypes.byref(c), c.cb):
                    return None
                return {"rss": c.WorkingSetSize / 2 ** 20, "peak": c.PeakWorkingSetSize / 2 ** 20}
            finally:
                k.CloseHandle(h)
        vals = {}
        for line in Path(f"/proc/{int(pid)}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                vals[line.split(":")[0]] = float(line.split()[1]) / 1024
        return {"rss": vals["VmRSS"], "peak": vals["VmHWM"]} if len(vals) == 2 else None
    except Exception:                                   # noqa: BLE001 — processus terminé entre-temps
        return None


def _parent_map() -> Dict[int, int]:
    """pid -> pid parent de tous les processus (Windows : Toolhelp32 ; Linux : /proc)."""
    out: Dict[int, int] = {}
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PE(ctypes.Structure):
                _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                            ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                            ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                            ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                            ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]
            k = ctypes.windll.kernel32
            k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            snap = k.CreateToolhelp32Snapshot(0x2, 0)
            try:
                e = PE()
                e.dwSize = ctypes.sizeof(PE)
                ok = k.Process32FirstW(snap, ctypes.byref(e))
                while ok:
                    out[int(e.th32ProcessID)] = int(e.th32ParentProcessID)
                    ok = k.Process32NextW(snap, ctypes.byref(e))
            finally:
                k.CloseHandle(snap)
            return out
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    out[int(d.name)] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    pass
    except Exception:                                   # noqa: BLE001
        pass
    return out


def _descendants(root: int, parents: Dict[int, int]) -> List[int]:
    kids: Dict[int, List[int]] = {}
    for p, pp in parents.items():
        if p != pp:
            kids.setdefault(pp, []).append(p)
    out, todo = [], list(kids.get(root, []))
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


class TreeSampler:
    """Arbitrage f (L11) : mémoire de TOUT l'arbre du sous-processus (lanceur du venv, interpréteur, éventuels
    processus ETS), échantillonnée toutes les 0,2 s. Publie le pic de la somme instantanée et, par processus, son
    pic propre ; borne prudente = somme des pics propres (jamais sous-estimée par l'échantillonnage)."""

    def __init__(self, pid: int, period: float = 0.2):
        import threading
        self.pid, self.period = pid, period
        self.peaks: Dict[int, float] = {}
        self.max_sum = 0.0
        self.samples = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        tree = [self.pid, *_descendants(self.pid, _parent_map())]
        tot = 0.0
        for p in tree:
            m = _pmc_mib(p)
            if m:
                tot += m["rss"]
                self.peaks[p] = max(self.peaks.get(p, 0.0), m["peak"])
        self.max_sum = max(self.max_sum, tot)
        self.samples += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.period)

    def start(self) -> "TreeSampler":
        self._t.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._t.join(timeout=5)
        return {"processes": len(self.peaks), "samples": self.samples, "max_sum_mib": round(self.max_sum, 1),
                "sum_of_peaks_mib": round(sum(self.peaks.values()), 1),
                "peaks_mib": {str(k): round(v, 1) for k, v in self.peaks.items()}}


def _free_gib() -> Optional[float]:
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 2 ** 30
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except Exception:                                   # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------- jeux et sceau
class SealedError(RuntimeError):
    """Jeu final demandé sans autorisation, ou déjà ouvert : refus, rien n'est généré."""


def seeds_for(jeu: str, authorization: Optional[str] = None) -> Dict[str, List[int]]:
    sys.path.insert(0, str(PERF))
    import m04_synth
    if jeu == "dev":
        return {c: [m04_synth.DEV_SEED + DEV_OFFSET[c]] for c in COMPANIES}
    if jeu != "final":
        raise ValueError(f"jeu inconnu : {jeu}")
    if not authorization or os.environ.get(AUTH_ENV) != "1":
        raise SealedError(f"jeu final refusé : autorisation L11 absente (--autorisation et {AUTH_ENV}=1)")
    if SEAL.exists():
        raise SealedError(f"jeu final déjà ouvert ({SEAL.name}) : aucun rejeu, le résultat publié reste celui-là")
    seeds = m04_synth.sealed_seeds(authorization)
    return {c: list(seeds) for c in COMPANIES}


def write_seal(authorization: str, sha: str, argv: List[str]) -> None:
    """Sceau d'ouverture unique, écrit AVANT toute génération du jeu final (écriture atomique, jamais écrasé)."""
    doc = {"opened_at": datetime.datetime.now().isoformat(timespec="seconds"), "authorization": authorization,
           "git_sha": sha, "command": argv, "policy": "ouverture unique ; en cas d'échec, l'échec est publié tel quel, "
           "aucun seuil n'est modifié et le jeu final n'est jamais rejoué (PLAN_VALIDATION.md §4, D-M04-24)"}
    tmp = SEAL.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if SEAL.exists():
        tmp.unlink()
        raise SealedError("sceau déjà présent")
    os.replace(tmp, SEAL)


def git_state() -> Dict[str, Any]:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = run("status", "--porcelain", "--", "src", "configs", "tests/validation", "tests/performance/m04_synth.py")
    return {"sha": run("rev-parse", "HEAD"), "l00_commit": run("rev-parse", L00_COMMIT), "dirty": bool(dirty)}


# --------------------------------------------------------------------------------------------- préparation
def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (extra or {}).items():
        out[k] = _deep_merge(out.get(k) or {}, v) if isinstance(v, dict) else v
    return out


def write_config(template: Path, data_dir: Path, run_dir: Path, seed: int, overrides: Dict[str, Any]) -> Path:
    import yaml
    c = yaml.safe_load(template.read_text(encoding="utf-8"))
    c["seed"] = int(seed)
    c["data"] = {**c["data"], "original_dir": str(data_dir), "sources_dir": str(run_dir / "sources"),
                 "files": {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"},
                 "excluded_series": []}
    c["paths"] = {**(c.get("paths") or {}), "runs_dir": str(run_dir / "runs"), "reports_dir": str(run_dir / "reports")}
    c = _deep_merge(c, overrides)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "pipeline.yaml"
    path.write_text(yaml.safe_dump(c, allow_unicode=True), encoding="utf-8")
    return path


def prepare_data(company: str, seed: int, data_dir: Path) -> Dict[str, Any]:
    """Écrit train / validation / test (vue moteur : ruptures rendues inconnues) ; renvoie découpage et profils."""
    sys.path.insert(0, str(PERF))
    import m04_synth
    kw = {k: v for k, v in COMPANIES[company].items() if k != "short"}
    if COMPANIES[company]["short"]:
        kw["profiles"] = m04_synth.SHORT_PROFILES
    raw, truth = m04_synth.company(seed, **kw)
    sp = m04_synth.splits(raw)
    view = m04_synth.engine_view(raw)
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        a, b = sp[split]
        part = view[(view["date"] >= a) & (view["date"] <= b)]
        part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / f"{split}.csv", index=False)
    return {"splits": {k: [str(sp[k][0].date()), str(sp[k][1].date())] for k in ("train", "validation", "test")},
            "split_profile": sp["profile"], "overrides": sp["overrides"], "profiles": dict(truth),
            "rows": int(len(view)), "series": int(view.groupby(["store_id", "product_id"]).ngroups)}


def extract_l00(work: Path) -> Path:
    """Code L00 exact (`git archive 3b1f1b7 src configs`), extrait une fois ; empreinte de l'archive publiée."""
    import hashlib
    import io
    import tarfile
    dest = work / "l00_src"
    stamp = dest / "l00_source.json"
    blob = subprocess.run(["git", "archive", "--format=tar", L00_COMMIT, "src", "configs"], cwd=ROOT,
                          capture_output=True, check=True).stdout
    if stamp.exists():
        # extraction déjà présente : réutilisée seulement si elle provient bien de 3b1f1b7 (même archive)
        if verify_l00_source(json.loads(stamp.read_text(encoding="utf-8")), hashlib.sha256(blob).hexdigest()):
            return dest
        raise RuntimeError(f"extraction L00 de {dest} étrangère à {L00_COMMIT} : dossier de travail à renouveler")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(dest, filter="data")
    full = subprocess.run(["git", "rev-parse", L00_COMMIT], cwd=ROOT, capture_output=True, text=True, check=True)
    stamp.write_text(json.dumps({"commit": full.stdout.strip(), "archive_sha256": hashlib.sha256(blob).hexdigest()}),
                     encoding="utf-8")
    return dest


def verify_l00_source(stamp: Dict[str, Any], archive_sha256: Optional[str] = None) -> bool:
    """La référence L00 provient-elle de `3b1f1b7` (commit complet et, si fourni, empreinte de l'archive) ?"""
    full = subprocess.run(["git", "rev-parse", L00_COMMIT], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    ok = stamp.get("commit") == full and full.startswith(L00_COMMIT)
    return ok and (archive_sha256 is None or stamp.get("archive_sha256") == archive_sha256)


def child_env(work: Path) -> Dict[str, str]:
    """Banc hors application : mode développement documenté (entraînement hors file autorisé seulement dans ce
    mode, `src.security.auth.training_context_required`), espaces et base de sécurité temporaires."""
    env = dict(os.environ)
    env.update(HORIZON_ENV="development", HORIZON_ENFORCE_TRAINING_CONTEXT="0", HORIZON_WARMUP="0",
               WORKSPACES_DIR=str(work / "workspaces"), HORIZON_SECURITY_DB=str(work / "workspaces" / ".sec.sqlite"),
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PIPELINE_CONFIG", None)
    return env


def run_child(kind: str, run_dir: Path, work: Path, code_root: Path) -> Dict[str, Any]:
    free = _free_gib()
    if free is not None and free < MIN_FREE_GIB:
        return {"status": "non mesuré", "motif": f"{free:.1f} Gio libres (minimum {MIN_FREE_GIB})"}
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child", kind, "--dir", str(run_dir),
           "--code", str(code_root)]
    t = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "child.out", "w", encoding="utf-8") as fo, open(run_dir / "child.err", "w",
                                                                         encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=code_root, env=child_env(work), stdout=fo, stderr=fe, text=True)
        sampler = TreeSampler(proc.pid).start()
        rc = proc.wait()
        tree = sampler.stop()
    err = (run_dir / "child.err").read_text(encoding="utf-8", errors="strict")
    if rc != 0:
        return {"status": "échec", "motif": (err.strip().splitlines() or ["?"])[-1][:400],
                "wall_s": round(time.perf_counter() - t, 1), "process_tree": tree}
    res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    res["wall_s"] = round(time.perf_counter() - t, 1)
    res["process_tree"] = tree
    # mesure retenue (critère 7) : la plus prudente des trois — pic propre de l'interpréteur, pic de la somme
    # instantanée de l'arbre, somme des pics propres de l'arbre ; aucune mesure → None (non vérifiable)
    cands = [x for x in (res.get("peak_rss_mib"), tree["max_sum_mib"] or None, tree["sum_of_peaks_mib"] or None)
             if x is not None]
    res["peak_rss_tree_mib"] = max(cands) if cands and tree["samples"] else None
    return res


# --------------------------------------------------------------------------------------------- sous-processus
def child_m04(run_dir: Path) -> Dict[str, Any]:
    from src.config import load_config
    from src.data.load import import_sources
    from src.evaluation.report import evaluate_test
    from src.models.train import run_training
    cfg = load_config(run_dir / "pipeline.yaml")
    import_sources(cfg)
    t = time.perf_counter()
    rd = run_training(cfg)
    train_s = time.perf_counter() - t
    t = time.perf_counter()
    out = evaluate_test(cfg, rd.name)
    test_s = time.perf_counter() - t
    return {"status": "ok", "train_s": round(train_s, 2), "test_s": round(test_s, 2), "peak_rss_mib": _peak_rss_mib(),
            "run_dir": str(rd), "report_dir": str(out)}


def child_l00(run_dir: Path) -> Dict[str, Any]:
    from src.config import load_config
    from src.data.load import import_sources, load_sales
    from src.data.split import rolling_origins
    from src.evaluation.backtest import ProductionDefaults, backtest
    from src.features.build import FeatureSpec
    from src.models import uncertainty
    from src.models.registry import load_json, load_model
    from src.models.train import run_training
    cfg = load_config(run_dir / "pipeline.yaml")
    import_sources(cfg)
    t = time.perf_counter()
    rd = run_training(cfg)
    train_s = time.perf_counter() - t
    run = load_json(rd / "run.json")
    t = time.perf_counter()
    spec = FeatureSpec.from_config(cfg)
    data = load_sales(cfg)
    t0, t1 = data.boundaries["test"]
    model = load_model(rd / "candidates" / f"{run['selected']}.pkl")
    p = backtest(ProductionDefaults(model, spec), data.df, rolling_origins(t0, t1, cfg.step_days), cfg.horizon, t1, spec)
    tables = load_json(rd / "quantiles.json")
    for lv in (0.1, 0.5, 0.9):
        p[f"q{lv}"] = uncertainty.quantile(tables.get("day"), p["y_pred"].to_numpy(float), lv)
    p.to_csv(run_dir / "l00_test.csv", index=False)
    test_s = time.perf_counter() - t
    return {"status": "ok", "train_s": round(train_s, 2), "test_s": round(test_s, 2), "peak_rss_mib": _peak_rss_mib(),
            "selected": run["selected"], "selection_reason": (load_json(rd / "selection.json") or {}).get("reason"),
            "scenario_test": "sans plan (ProductionDefaults L00)"}


def child_main(kind: str, run_dir: Path, code: Path) -> int:
    sys.path.insert(0, str(code))                       # L00 : code extrait ; M04 : dépôt courant
    res = child_m04(run_dir) if kind == "m04" else child_l00(run_dir)
    (run_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------------- analyse
def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _key(df):
    return list(zip(df["series_key"], df["origin"].astype(str), df["h"].astype(int)))


def common_rows(frames: Dict[str, "Any"]):
    """Population commune : (série, origine, h ≤ 7) à vérité ET prévision connues pour chaque moteur."""
    keys = None
    for df in frames.values():
        ok = df[(df["h"] <= 7) & df["y_true"].notna() & df["y_pred"].notna()]
        k = set(_key(ok))
        keys = k if keys is None else keys & k
    return keys or set()


def coverage_vs_l00(frames: Dict[str, "Any"]) -> Dict[str, Any]:
    """Arbitrage b (L11) : lignes (série, origine, h ≤ 7) à vérité connue et PRÉVUES par L00 que M04 ne prévoit
    pas (prévision absente ou ligne manquante) = abstentions supplémentaires de M04, publiées à part de la
    comparaison d'erreurs ; jamais remplacées par 0 ni par une pénalité. Couverture de chaque moteur publiée."""
    def pred_keys(df):
        d = df[(df["h"] <= 7) & df["y_true"].notna() & df["y_pred"].notna()]
        return set(_key(d))

    def truth_keys(df):
        d = df[(df["h"] <= 7) & df["y_true"].notna()]
        return set(_key(d))
    l00 = pred_keys(frames["l00"])
    m04 = pred_keys(frames["m04"])
    extra = sorted(l00 - m04)
    cov = {}
    for k, v in frames.items():
        t = truth_keys(v)
        cov[k] = {"admissible": len(t), "predicted": len(pred_keys(v)),
                  "coverage": (len(pred_keys(v)) / len(t)) if t else None}
    return {"extra_abstentions_vs_l00": len(extra), "extra_keys": extra, "coverage": cov}


def horizon_proof(q: Dict[str, Any]) -> Dict[str, Any]:
    """Arbitrage g (L11) : « évalué » exige une mesure réellement calculée (chaque tranche évaluée porte des
    effectifs et une WAPE finie) ; « non évalué » exige un motif. Un statut seul ne suffit pas."""
    st = q.get("status")
    bands = q.get("bands") or []
    if st == "évalué":
        ok = bool(bands) and all(b.get("status") == "évalué" and (b.get("n") or 0) > 0
                                 and _f(b.get("WAPE")) is not None and (b.get("origins") or 0) >= 1 for b in bands)
        return {"status": st, "ok": ok, "motif": None if ok else "statut « évalué » sans mesure chiffrée"}
    if st == "non évalué":
        motif = q.get("motif") or "; ".join(b.get("motif") for b in bands if b.get("motif"))
        return {"status": st, "ok": bool(motif), "motif": motif or "« non évalué » sans motif"}
    return {"status": st, "ok": False, "motif": "horizon absent du run"}


def restrict(df, keys):
    import pandas as pd
    d = df[df["h"] <= 7]
    return d[pd.Series(_key(d), index=d.index).isin(keys)] if len(d) else d


def unit_metrics(df) -> Dict[str, Any]:
    """weekly_WAPE (semaines complètes h 1-7), WAPE, biais relatif, effectifs ; indéfini → None + motif."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from src.models import uncertainty
    n, origins = int(len(df)), int(df["origin"].nunique()) if len(df) else 0
    wk = uncertainty.weekly(df[["series_key", "origin", "h", "y_true", "y_pred"]]) if n else df.iloc[0:0]
    out = {"rows": n, "origins": origins, "weeks": int(len(wk)), "volume": _f(df["y_true"].sum()) if n else 0.0,
           "weekly_WAPE": None, "WAPE": None, "bias_pct": None, "motif": None}
    if origins < MIN_ORIGINS or n < MIN_ROWS:
        out["motif"] = f"effectif insuffisant ({origins} origines, {n} lignes ; minimum {MIN_ORIGINS} et {MIN_ROWS})"
        return out
    y, f = df["y_true"].to_numpy(float), df["y_pred"].to_numpy(float)
    if y.sum() <= 0:
        out["motif"] = "volume_nul"
        return out
    out["WAPE"] = float(np.abs(f - y).sum() / y.sum())
    out["bias_pct"] = float((f - y).sum() / y.sum())
    if len(wk) < MIN_WEEKS:
        out["motif"] = f"{len(wk)} semaine(s) complète(s) (minimum {MIN_WEEKS})"
    elif wk["y_true"].sum() > 0:
        out["weekly_WAPE"] = float(np.abs(wk["y_pred"] - wk["y_true"]).sum() / wk["y_true"].sum())
    return out


def mean_over_seeds(values: List[Optional[float]]) -> Optional[float]:
    """Moyenne des graines (§4.2) ; une graine non vérifiable rend la métrique d'entreprise non vérifiable."""
    return None if not values or any(v is None for v in values) else float(sum(values) / len(values))


def _status(ok: Optional[bool]) -> str:
    return "non vérifiable" if ok is None else ("satisfait" if ok else "non satisfait")


def analyse_seed(company: str, seed: int, d: Dict[str, Any]) -> Dict[str, Any]:
    """Métriques d'une (entreprise, graine) : M04 (graines 42 et 7), L00, baselines, profils, intervalles."""
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from src.models import uncertainty
    from src.models.registry import load_json
    m = {s: d["m04"][s] for s in TRAINING_SEEDS}
    if any(r.get("status") != "ok" for r in m.values()) or d["l00"].get("status") != "ok":
        return {"status": "non mesuré", "motif": "un sous-processus a échoué ou n'a pas été lancé",
                "children": {"m04": m, "l00": d["l00"]}}
    runs = {s: Path(m[s]["run_dir"]) for s in TRAINING_SEEDS}
    reps = {s: Path(m[s]["report_dir"]) for s in TRAINING_SEEDS}
    preds = pd.read_csv(reps[42] / "test_predictions.csv")
    run42 = load_json(runs[42] / "run.json")
    sel = run42["selected"]
    frames = {"m04": preds[preds["model"] == sel]}
    for b in BASELINES:
        if b in set(preds["model"]):
            frames[b] = preds[preds["model"] == b]
    l00 = pd.read_csv(Path(d["l00_dir"]) / "l00_test.csv")
    frames["l00"] = l00
    p7 = pd.read_csv(reps[7] / "test_predictions.csv")
    sel7 = load_json(runs[7] / "run.json")["selected"]
    frames_7 = p7[p7["model"] == sel7]
    for k in frames:
        frames[k] = frames[k].assign(origin=frames[k]["origin"].astype(str))
    frames_7 = frames_7.assign(origin=frames_7["origin"].astype(str))
    keys = common_rows(frames)
    abst = {k: int((v[(v["h"] <= 7)]["y_true"].notna() & v[(v["h"] <= 7)]["y_pred"].isna()).sum()) for k, v in frames.items()}
    cv = coverage_vs_l00(frames)
    extra_keys = cv.pop("extra_keys")
    cv["extra_keys_sample"] = [list(k) for k in extra_keys[:20]]       # preuve : premières lignes concernées
    res: Dict[str, Any] = {"status": "mesuré", "common_rows": len(keys), "abstentions": abst, "coverage": cv,
                           "selected": {"m04_seed42": sel, "m04_seed7": sel7, "l00": d["l00"].get("selected")},
                           "engines": {k: unit_metrics(restrict(v, keys)) for k, v in frames.items()}}
    keys7 = keys & common_rows({"a": frames["m04"], "b": frames_7})
    res["stability"] = {"m04_seed42": unit_metrics(restrict(frames["m04"], keys7))["weekly_WAPE"],
                        "m04_seed7": unit_metrics(restrict(frames_7, keys7))["weekly_WAPE"], "rows": len(keys7)}
    prof_map = d["profiles"]
    res["profiles"] = {}
    for prof in sorted(set(prof_map.values())):
        ks = {k for k in keys if prof_map.get(k[0]) == prof}
        res["profiles"][prof] = {e: unit_metrics(restrict(v, ks)) for e, v in frames.items()}
        res["profiles"][prof]["extra_abstentions_vs_l00"] = sum(1 for k in extra_keys if prof_map.get(k[0]) == prof)
        if prof == "toujours_nul":
            mm = restrict(frames["m04"], ks)
            res["profiles"][prof]["share_positive_forecasts"] = _f((mm["y_pred"] > 0).mean()) if len(mm) else None
    # intervalles (critère 5) : quantiles M04 étalonnés (bloc d'étalonnage) appliqués au modèle ré-entraîné, au jour
    tables = load_json(runs[42] / "quantiles.json")
    day = (tables or {}).get("day")
    mm = restrict(frames["m04"], keys).copy()
    lv = uncertainty.table_levels(day)
    q = uncertainty.quantiles(day, mm["y_pred"].to_numpy(float)) if day else {}
    ll = restrict(frames["l00"], keys)
    ll = ll.set_index(pd.Index(_key(ll))).reindex(pd.Index(_key(mm)))
    import numpy as np
    # niveau non étalonné (quantiles tous NaN) = abstention : absent, jamais compté comme couvert
    iv = {"levels": lv, "rows": int(len(mm)),
          "m04": {"y": mm["y_true"].tolist(), **{str(a): q[a].tolist() for a in q if a in (0.025, 0.1, 0.5, 0.9, 0.975)
                                                  and np.isfinite(np.asarray(q[a], float)).any()}},
          "l00": {str(a): ll[f"q{a}"].tolist() for a in (0.1, 0.5, 0.9) if f"q{a}" in ll}}
    res["interval_rows"] = iv
    # critères 4 et 8 : lus dans les artefacts de chaque run M04
    rep42 = load_json(reps[42] / "metrics_test.json")
    res["horizons"] = {s: {h: horizon_proof((load_json(runs[s] / "run.json").get("horizons") or {}).get(h) or {})
                           for h in HORIZONS_OFFERED} for s in TRAINING_SEEDS}
    res["horizon_motifs_ok"] = all(v["ok"] for s in TRAINING_SEEDS for v in res["horizons"][s].values())
    res["scenario"] = {"run_protocol": (run42.get("protocol") or {}).get("information_scenario"),
                       "metrics_test": rep42.get("information_scenario"),
                       "availability": (run42.get("availability") or {}).get("scenario")}
    rk = ("train_s", "test_s", "peak_rss_mib", "peak_rss_tree_mib", "process_tree", "wall_s")
    res["resources"] = {s: {k: m[s].get(k) for k in rk} for s in TRAINING_SEEDS} | {
        "l00": {k: d["l00"].get(k) for k in rk}}
    # arbitrage c (L11) : repli = baseline retenue par la règle de sélection sur la VALIDATION (seed 42, celle des
    # métriques) ; le critère 2 vérifie ensuite qu'il s'agit bien de la meilleure baseline du profil
    res["selected_baseline"] = sel if sel in BASELINES else None
    return res


def _pinball(y, q, a) -> Optional[float]:
    import numpy as np
    y, q = np.asarray(y, float), np.asarray(q, float)
    ok = np.isfinite(y) & np.isfinite(q)
    if not ok.any():
        return None
    d = y[ok] - q[ok]
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def interval_summary(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Critère 5 sur l'union des lignes des graines (§4.2) : couverture 80 % et 95 % centrale, largeur, pinball."""
    import numpy as np
    if any(r.get("status") != "mesuré" for r in seed_results):
        return {"status": "non vérifiable", "motif": "graine non mesurée"}
    ys, m, l0 = [], {k: [] for k in ("0.025", "0.1", "0.5", "0.9", "0.975")}, {k: [] for k in ("0.1", "0.5", "0.9")}
    abstained = []
    for r in seed_results:
        iv = r["interval_rows"]
        n = len(iv["m04"]["y"])
        ys += iv["m04"]["y"]
        for k in m:
            vals = iv["m04"].get(k)
            if vals is None:
                abstained.append(k)
            m[k] += vals if vals is not None else [float("nan")] * n
        for k in l0:
            l0[k] += iv["l00"].get(k) or [float("nan")] * n
    y = np.asarray(ys, float)
    arr = {k: np.asarray(v, float) for k, v in m.items()}
    out: Dict[str, Any] = {"rows": int(len(y)), "abstained_levels": sorted(set(abstained))}

    def cov(lo, hi):
        ok = np.isfinite(arr[lo]) & np.isfinite(arr[hi])
        if ok.sum() < MIN_COVERAGE_ROWS or (~ok).any():
            return None, int(ok.sum())
        return float(np.mean((y >= arr[lo]) & (y <= arr[hi]))), int(ok.sum())
    out["coverage_80"], out["n_80"] = cov("0.1", "0.9")
    out["coverage_95_central"], out["n_95"] = cov("0.025", "0.975")
    ybar = float(np.mean(y)) if len(y) else None
    w = arr["0.9"] - arr["0.1"]
    out["width_80_mean"] = _f(np.nanmean(w)) if np.isfinite(w).any() else None
    out["relative_width_80"] = (out["width_80_mean"] / ybar) if out["width_80_mean"] is not None and ybar else None
    out["pinball_10_50_90"] = {"m04": None, "l00": None}
    # ML-48 (L11-BIS) : une seule population pour les 3 niveaux et les 2 moteurs ; publiée seulement si elle
    # couvre toutes les lignes (une valeur absente ne retire jamais une ligne difficile à un seul moteur)
    la = {k: np.asarray(l0[k], float) for k in ("0.1", "0.5", "0.9")}
    ok_rows = np.isfinite(y)
    for k in ("0.1", "0.5", "0.9"):
        ok_rows &= np.isfinite(arr[k]) & np.isfinite(la[k])
    out["pinball_rows"] = int(ok_rows.sum())
    out["n_by_level"] = {"m04": {k: int(np.isfinite(v).sum()) for k, v in arr.items()},
                         "l00": {k: int(np.isfinite(v).sum()) for k, v in la.items()}}
    if len(y) and ok_rows.all():
        pm = [_pinball(y, arr[k], float(k)) for k in ("0.1", "0.5", "0.9")]
        pl = [_pinball(y, la[k], float(k)) for k in ("0.1", "0.5", "0.9")]
        out["pinball_10_50_90"] = {"m04": float(np.mean(pm)), "l00": float(np.mean(pl))}
    l0w = np.asarray(l0["0.9"], float) - np.asarray(l0["0.1"], float)
    out["l00_width_80_mean"] = _f(np.nanmean(l0w)) if np.isfinite(l0w).any() else None
    return out


def reference_seconds_l00() -> Optional[float]:
    """Référence du critère 7 (§4.2) : apprentissage + prévision de validation et de test de L00, entreprise longue
    de développement (`reference_l00.json`, même machine)."""
    p = ROOT / "docs" / "module_04" / "benchmark" / "reference_l00.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    tot = 0.0
    for v in doc["companies"]["long"]["models"].values():
        tot += sum(float(v.get(k) or 0) for k in ("fit_s", "val_predict_s", "refit_s", "test_predict_s"))
    return round(tot, 2)


def ci_check(evidence: Optional[str], sha: Optional[str]) -> Dict[str, Any]:
    """Arbitrage i (L11) : preuve « <sha>:<run-id>:success » d'une CI Linux + Windows (suite complète, dont les
    tests de sécurité M02) sur le SHA EXACT exécuté ; sinon non vérifiable."""
    if not evidence:
        return {"status": "non vérifiable", "evidence": None, "motif": "aucune preuve CI fournie (--ci-evidence)"}
    parts = evidence.split(":")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        return {"status": "non vérifiable", "evidence": evidence, "motif": "format attendu <sha>:<run-id>:<conclusion>"}
    ev_sha, run_id, concl = parts
    if not sha or len(ev_sha) < 7 or not sha.startswith(ev_sha):
        return {"status": "non vérifiable", "evidence": evidence, "motif": f"SHA de la preuve ({ev_sha}) différent "
                f"du SHA exécuté ({sha})"}
    ok = concl == "success"
    return {"status": "satisfait" if ok else "non satisfait", "evidence": evidence, "run_id": run_id,
            "motif": None if ok else f"CI : {concl}"}


def criteria(per: Dict[str, List[Dict[str, Any]]], ci_evidence: Optional[str],
             sha: Optional[str] = None) -> Dict[str, Any]:
    """Verdict automatique des neuf critères gelés, entreprise par entreprise (§4 ; arbitrages L11 a-i)."""
    out: Dict[str, Any] = {}

    def comp(company, engine, metric="weekly_WAPE"):
        return mean_over_seeds([(r.get("engines") or {}).get(engine, {}).get(metric) if r.get("status") == "mesuré"
                                else None for r in per[company]])
    c1, c2, c3, c5, c6, c7, c8 = ({} for _ in range(7))
    for c, rs in per.items():
        m, l0, wm = comp(c, "m04"), comp(c, "l00"), comp(c, "weekday_mean")
        ok = None if None in (m, l0, wm) else (m <= l0 and m <= wm)
        # arbitrage b : toute abstention supplémentaire de M04 sur une ligne admissible prévue par L00 compromet
        # la non-régression (jamais compensée par une pénalité numérique)
        extra = [(r.get("coverage") or {}).get("extra_abstentions_vs_l00") if r.get("status") == "mesuré" else None
                 for r in rs]
        if any(e is None for e in extra):
            ok = None
        elif sum(extra) > 0:
            ok = False
        c1[c] = {"status": _status(ok), "m04": m, "l00": l0, "weekday_mean": wm,
                 "seeds_weekly_WAPE": {e: [(r.get("engines") or {}).get(e, {}).get("weekly_WAPE")
                                           if r.get("status") == "mesuré" else None for r in rs]
                                       for e in ("m04", "l00", "weekday_mean")},
                 "extra_abstentions_vs_l00": extra,
                 "coverage": [r.get("coverage") for r in rs],
                 "motif": (f"{sum(extra)} abstention(s) supplémentaire(s) de M04 sur des lignes prévues par L00"
                           if all(e is not None for e in extra) and sum(extra) > 0 else None)}
        profs: Dict[str, Any] = {}
        measured = [r for r in rs if r.get("status") == "mesuré"]
        names = sorted({p for r in measured for p in r["profiles"]}) if len(measured) == len(rs) else []
        for p in names:
            if p == "toujours_nul":
                profs[p] = {"status": "inapplicable", "motif": "volume nul par construction",
                            "share_positive_forecasts": [r["profiles"][p].get("share_positive_forecasts") for r in rs]}
                continue
            pm = mean_over_seeds([r["profiles"].get(p, {}).get("m04", {}).get("weekly_WAPE") for r in rs])
            bb = {b: mean_over_seeds([r["profiles"].get(p, {}).get(b, {}).get("weekly_WAPE") for r in rs])
                  for b in BASELINES}
            best = min((v for v in bb.values() if v is not None), default=None)
            best_name = min((b for b, v in bb.items() if v is not None), key=lambda b: bb[b], default=None)
            # arbitrage c : repli valable seulement si la baseline retenue sur la VALIDATION est, pour chaque
            # graine, la meilleure baseline du profil ; une baseline retenue globalement ne suffit pas d'office
            chosen = [r.get("selected_baseline") for r in rs]
            fb = best_name is not None and all(x == best_name for x in chosen)
            ok_p = True if fb else (None if pm is None or None in bb.values() else pm <= PROFILE_TOLERANCE * best)
            ex_p = [r["profiles"].get(p, {}).get("extra_abstentions_vs_l00") for r in rs]
            if ok_p is not False and any(e is None for e in ex_p):
                ok_p = None
            elif any((e or 0) > 0 for e in ex_p):
                ok_p = False
            bias = mean_over_seeds([r["profiles"].get(p, {}).get("m04", {}).get("bias_pct") for r in rs])
            vol0 = all((r["profiles"].get(p, {}).get("m04", {}).get("motif") == "volume_nul") for r in rs)
            profs[p] = {"status": _status(ok_p), "m04": pm, "baselines": bb, "best_baseline": best_name,
                        "fallback": fb, "selected_baselines": chosen, "extra_abstentions_vs_l00": ex_p,
                        "bias_pct": bias, "bias_status": "inapplicable" if vol0 else _status(
                            None if bias is None else abs(bias) <= BIAS_PROFILE)}
        st2 = [v["status"] for v in profs.values() if v["status"] != "inapplicable"]
        c2[c] = {"status": "non vérifiable" if not names else ("satisfait" if all(s == "satisfait" for s in st2)
                                                               else ("non vérifiable" if "non vérifiable" in st2
                                                                     else "non satisfait")),
                 "profiles": profs}
        gb = comp(c, "m04", "bias_pct")
        pb = [v["bias_status"] for v in profs.values() if v.get("bias_status") not in (None, "inapplicable")]
        ok3 = None if gb is None or "non vérifiable" in pb else (abs(gb) <= BIAS_GLOBAL and all(s == "satisfait" for s in pb))
        c3[c] = {"status": _status(ok3), "global_bias_pct": gb}
        iv = interval_summary(rs)
        cov80, cov95 = iv.get("coverage_80"), iv.get("coverage_95_central")
        pin = iv.get("pinball_10_50_90") or {}
        ok5 = None if None in (cov80, cov95, pin.get("m04"), pin.get("l00")) else (
            COVERAGE_80[0] <= cov80 <= COVERAGE_80[1] and cov95 >= COVERAGE_95_MIN and pin["m04"] <= pin["l00"])
        c5[c] = {"status": _status(ok5) if not iv.get("abstained_levels") else "non satisfait", **iv,
                 "motif": ("étalonnage en abstention : critère non satisfait (§4.2)" if iv.get("abstained_levels")
                           else None)}
        m42 = mean_over_seeds([r.get("stability", {}).get("m04_seed42") if r.get("status") == "mesuré" else None for r in rs])
        m7 = mean_over_seeds([r.get("stability", {}).get("m04_seed7") if r.get("status") == "mesuré" else None for r in rs])
        # arbitrage e : formule gelée sur les moyennes des graines ; écarts individuels publiés en plus
        indiv = []
        for r in rs:
            st = r.get("stability") or {}
            a_, b_ = st.get("m04_seed42"), st.get("m04_seed7")
            indiv.append(None if a_ is None or b_ is None or min(a_, b_) == 0 else abs(a_ - b_) / min(a_, b_))
        rows7 = [(r.get("stability") or {}).get("rows") for r in rs]
        if m42 is None or m7 is None:
            c6[c] = {"status": "non vérifiable", "gap": None, "seed_gaps": indiv, "rows": rows7}
        elif min(m42, m7) == 0:
            c6[c] = {"status": "inapplicable", "gap": None, "motif": "min(m42, m7) = 0", "seed_gaps": indiv}
        else:
            c6[c] = {"status": "mesuré", "gap": abs(m42 - m7) / min(m42, m7), "m42": m42, "m7": m7,
                     "seed_gaps": indiv, "rows": rows7}
        secs = [None if r.get("status") != "mesuré" else (_f(r["resources"][42]["train_s"]) or 0) + (_f(r["resources"][42]["test_s"]) or 0)
                for r in rs]
        # arbitrage f : pic mémoire de tout l'arbre du sous-processus (mesure la plus prudente) ; temps L00 rejoué
        # sur la même graine publié pour juger la comparabilité (la référence gelée reste reference_l00.json)
        rss = [r["resources"][s].get("peak_rss_tree_mib") for r in rs if r.get("status") == "mesuré"
               for s in TRAINING_SEEDS]
        l00s = [None if r.get("status") != "mesuré" else (_f(r["resources"]["l00"]["train_s"]) or 0)
                + (_f(r["resources"]["l00"]["test_s"]) or 0) for r in rs]
        c7[c] = {"m04_seconds_mean": mean_over_seeds(secs), "m04_seconds": secs,
                 "peak_rss_mib_max": max([x for x in rss if x is not None], default=None),
                 "rss_unmeasured": sum(1 for x in rss if x is None) + sum(1 for r in rs if r.get("status") != "mesuré"),
                 "l00_replay_seconds": l00s, "measure": "run_training + evaluate_test (graine 42) ; RSS = arbre"}
        c8[c] = {"status": _status(None if any(r.get("status") != "mesuré" for r in rs) else all(
            r["scenario"]["run_protocol"] == "sans_plan" and r["scenario"]["metrics_test"] == "sans_plan" for r in rs)),
                 "scenarios": [r.get("scenario") for r in rs]}
    gaps = [v["gap"] for v in c6.values() if v["status"] == "mesuré"]
    st6 = "non vérifiable" if any(v["status"] == "non vérifiable" for v in c6.values()) else (
        "satisfait" if all(g <= STABILITY_MAX for g in gaps) else "non satisfait")
    ref = reference_seconds_l00()
    lng = c7.get("long", {})
    ok7 = None if lng.get("m04_seconds_mean") is None or lng.get("peak_rss_mib_max") is None or lng.get("rss_unmeasured") \
        else (lng["m04_seconds_mean"] <= TIME_FACTOR * ref and all(
            (v.get("peak_rss_mib_max") or 0) <= RSS_MAX_MIB for v in c7.values()))
    h_ok = None if any(r.get("status") != "mesuré" for rs in per.values() for r in rs) else all(
        r["horizon_motifs_ok"] for rs in per.values() for r in rs)
    out["1_non_regression"] = {"by_company": c1}
    out["2_par_profil"] = {"by_company": c2}
    out["3_biais"] = {"by_company": c3}
    out["4_horizons"] = {"status": _status(h_ok), "detail": {c: [r.get("horizons") for r in rs] for c, rs in per.items()}}
    out["5_intervalles"] = {"by_company": c5, "criterion_95": "intervalle central P2,5-P97,5 (décision du 25/12/2026)"}
    out["6_stabilite"] = {"status": st6, "by_company": c6, "max_gap": max(gaps) if gaps else None}
    out["7_ressources"] = {"status": _status(ok7), "by_company": c7, "l00_reference_s": ref,
                           "limit_s": TIME_FACTOR * ref, "rss_limit_mib": RSS_MAX_MIB}
    out["8_scenario"] = {"by_company": c8}
    out["9_non_regression_suite"] = ci_check(ci_evidence, sha)
    for k, v in out.items():
        if "by_company" in v and "status" not in v:
            sts = [x["status"] for x in v["by_company"].values()]
            v["status"] = ("satisfait" if all(s in ("satisfait", "inapplicable") for s in sts)
                           else "non vérifiable" if "non vérifiable" in sts else "non satisfait")
    return out


def write_json_atomic(path: Path, doc: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def checkpoint(work: Path, out: Path, header: Dict[str, Any], per: Dict[str, List[Dict[str, Any]]],
               progress: str) -> None:
    """Preuve en cas d'interruption (L11 §2) : après chaque graine, état complet (lignes d'intervalles comprises)
    dans le dossier de travail, et copie sans lignes brutes à côté du résultat. Aucune reprise automatique : un
    jeu final interrompu n'est jamais relancé sans décision explicite (sceau et partiels conservés)."""
    import copy
    doc = {**header, "status": "PARTIEL — campagne en cours ou interrompue", "progress": progress,
           "written_at": datetime.datetime.now().isoformat(timespec="seconds"), "per_company_seed": per}
    write_json_atomic(work / "partiel.json", doc)
    light = copy.deepcopy(per)
    strip_rows(light)
    write_json_atomic(out.with_name(out.stem + ".partiel.json"), {**doc, "per_company_seed": light})


def strip_rows(per: Dict[str, List[Dict[str, Any]]]) -> None:
    """Les lignes brutes des intervalles servent au calcul ; le JSON publié garde les effectifs."""
    for rs in per.values():
        for r in rs:
            if "interval_rows" in r:
                r["interval_rows"] = {"levels": r["interval_rows"]["levels"], "rows": r["interval_rows"]["rows"]}


# --------------------------------------------------------------------------------------------- orchestration
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", choices=("m04", "l00"))
    ap.add_argument("--dir")
    ap.add_argument("--code")
    ap.add_argument("--jeu", choices=("dev", "final"))
    ap.add_argument("--autorisation")
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--companies", default="long,court")
    ap.add_argument("--ci-evidence", help="SHA:run-id:conclusion de la CI (critère 9), hors runner")
    a = ap.parse_args(argv)
    if a.child:
        return child_main(a.child, Path(a.dir), Path(a.code))
    sys.path.insert(0, str(ROOT))                   # parent seulement : un enfant L00 n'importe que le code L00
    if not (a.jeu and a.work and a.out):
        ap.error("--jeu, --work et --out sont requis")
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt (dossier QA temporaire)")
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(
        '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    state = git_state()
    if a.jeu == "final" and state["dirty"]:
        raise SealedError("jeu final refusé : arbre de travail modifié (src, configs, runner) — SHA non reproductible")
    companies = [c for c in a.companies.split(",") if c]
    seeds = seeds_for(a.jeu, a.autorisation)            # final : refus sans autorisation, AVANT toute génération
    if a.jeu == "final":
        write_seal(a.autorisation, state["sha"], sys.argv)
    l00 = extract_l00(work)
    l00_src = json.loads((l00 / "l00_source.json").read_text(encoding="utf-8"))
    if not verify_l00_source(l00_src):
        raise RuntimeError(f"référence L00 étrangère à {L00_COMMIT}")
    out = Path(a.out)
    header = {"runner": "tests/validation/runner_m04_l11.py", "jeu": a.jeu, "git": state, "l00_source": l00_src}
    started = time.perf_counter()
    per: Dict[str, List[Dict[str, Any]]] = {}
    for c in companies:
        per[c] = []
        for s in seeds[c]:
            base = work / f"{c}_{s if a.jeu == 'dev' else 'g' + str(seeds[c].index(s) + 1)}"
            info = prepare_data(c, s, base / "data")
            d: Dict[str, Any] = {"m04": {}, "profiles": info["profiles"]}
            for ts in TRAINING_SEEDS:
                rd = base / f"m04_seed{ts}"
                write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, ts, info["overrides"])
                d["m04"][ts] = run_child("m04", rd, work, ROOT)
                print(f"{c} graine {seeds[c].index(s) + 1} M04 seed {ts} : {d['m04'][ts].get('status')} "
                      f"({d['m04'][ts].get('wall_s')} s)", flush=True)
            rd = base / "l00"
            write_config(l00 / "configs" / "pipeline.yaml", base / "data", rd, 42, info["overrides"])
            d["l00"] = run_child("l00", rd, work, l00)
            d["l00_dir"] = str(rd)
            print(f"{c} graine {seeds[c].index(s) + 1} L00 : {d['l00'].get('status')} ({d['l00'].get('wall_s')} s)",
                  flush=True)
            try:
                r = analyse_seed(c, s, d)
            except Exception as exc:                      # publié tel quel : jamais d'exclusion silencieuse
                r = {"status": "non mesuré", "motif": f"analyse impossible : {type(exc).__name__}: {exc}"[:400],
                     "children": {"m04": d["m04"], "l00": d["l00"]}}
            r["data"] = {k: v for k, v in info.items() if k != "profiles"}
            r["seed_label"] = s if a.jeu == "dev" else f"graine finale {seeds[c].index(s) + 1}"
            per[c].append(r)
            checkpoint(work, out, header, per, f"{c} graine {seeds[c].index(s) + 1}/{len(seeds[c])} analysée")
    crit = criteria(per, a.ci_evidence, state["sha"])
    strip_rows(per)
    doc = {**header,
           "label": ("ESSAI TECHNIQUE sur les données de DÉVELOPPEMENT : aucune conclusion sur les critères"
                     if a.jeu == "dev" else "VALIDATION FINALE L11 — résultat publié tel quel"),
           "python": sys.version.split()[0], "elapsed_s": round(time.perf_counter() - started, 1),
           "criteria": crit, "per_company_seed": per,
           "thresholds": {"min_origins": MIN_ORIGINS, "min_rows": MIN_ROWS, "min_weeks": MIN_WEEKS,
                          "min_coverage_rows": MIN_COVERAGE_ROWS, "profile_tolerance": PROFILE_TOLERANCE,
                          "bias_global": BIAS_GLOBAL, "bias_profile": BIAS_PROFILE, "coverage_80": COVERAGE_80,
                          "coverage_95_min": COVERAGE_95_MIN, "stability_max": STABILITY_MAX,
                          "time_factor": TIME_FACTOR, "rss_max_mib": RSS_MAX_MIB}}
    write_json_atomic(out, doc)
    out.with_name(out.stem + ".partiel.json").unlink(missing_ok=True)   # remplacé par le résultat complet
    print(json.dumps({k: v.get("status") for k, v in crit.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
