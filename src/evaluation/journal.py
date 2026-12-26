"""Journal des prévisions ÉMISES (M04-L13, ML-50).

Le suivi historique (`tracking.track`) rejoue le modèle en service sur le panel ACTUEL : une vente corrigée
après coup change la « prévision passée ». Le journal conserve au contraire ce qui a réellement été montré
ou exporté, au moment où le service l'a calculé, et ne le réécrit jamais.

Une émission = (run, version de données, origine, horizon, scénario). Elle est écrite une seule fois, de façon
atomique, dans `<run>/journal/<issue_id>.csv` (lignes) et `<issue_id>.json` (métadonnées). Une émission déjà
écrite n'est jamais modifiée : une correction des données produit une NOUVELLE émission (autre version).

Réels : à la première évaluation où un réel est connu, il est figé comme « réel initial » (avec la version de
données qui l'a fourni) dans `<issue_id>.actuals.csv`. Une valeur différente lue plus tard est publiée comme
« réel corrigé », à côté, jamais à la place. Les indicateurs du journal sont calculés sur les réels INITIAUX ;
ceux sur les réels corrigés sont publiés à part, avec le nombre de lignes corrigées.

Aucune information postérieure à l'émission n'entre dans la prévision journalisée : elle est copiée telle
quelle depuis le calcul du service. Aucun réentraînement n'est déclenché d'ici.

Conservation (consolidation complémentaire K1) : `archive` range, sur demande explicite et jamais d'office, les
émissions d'origine antérieure à une date dans `journal/archive/<AAAA-MM>[-k].zip` (deflate), qui contient les
fichiers d'origine OCTET POUR OCTET et un manifeste (SHA-256, taille). Les fichiers libres ne sont retirés qu'après
relecture complète et vérification des empreintes ; un échec laisse tout en place. Rien n'est purgé ; les réels
initiaux (`.actuals.csv`, qui peuvent encore s'enrichir) restent libres. `scan`, `load_rows` et `record` lisent les
émissions libres et archivées de la même façon : une émission archivée n'est jamais réémise. Une archive
illisible, un membre altéré ou un nom sortant du journal est compté comme illisible, jamais ignoré en silence.

Consolidation métier (lot D) : l'archivage en exécution tient un verrou propre au journal
(`<run>/.journal-archive.lock`,
refus immédiat si un autre archivage est en cours) et relit chaque fichier libre juste avant de le retirer : un fichier
absent ou différent de ce qui a été archivé (écriture concurrente) annule le mois concerné — l'archive neuve est
retirée, les fichiers libres restent en place, le conflit est compté. La simulation publie l'inventaire des
émissions et une estimation de l'espace récupérable. Commande : `python -m src.evaluation.journal_cli`.
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCHEMA = 1
DIRNAME = "journal"
SANS_PLAN = "sans_plan"
INTERVAL_COLS = ("mediane", "bas_80", "haut_80", "bas_95", "haut_95")
_REQUIRED = ("issue_id", "origin", "issued_at", "date_col", "series_cols", "scenario", "dataset_version_id", "model")
ARCHIVE_DIRNAME = "archive"
ARCHIVE_SCHEMA = 1
MANIFEST = "manifest.json"
_MEMBER = re.compile(r"^[0-9a-f]{20}\.(json|csv)$")      # seuls noms admis dans une archive (aucun chemin)
_ARCHIVE = re.compile(r"^\d{4}-\d{2}(-\d+)?\.zip$")


def issue_id(run_id: str, dataset_version_id: Optional[str], origin: str, horizon: int, scenario: str) -> str:
    raw = "|".join([str(run_id), str(dataset_version_id or "non_versionne"), str(origin), str(int(horizon)),
                    str(scenario)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def journal_dir(run_dir: Path) -> Path:
    return Path(run_dir) / DIRNAME


def record(run_dir: Path, per: pd.DataFrame, *, run: Dict[str, Any], info: Dict[str, Any], date_col: str,
           series_cols: Sequence[str], horizon: int, dataset_version_id: Optional[str], dataset_status: str,
           scenario: str = SANS_PLAN, quantiles: Optional[Dict[float, np.ndarray]] = None,
           issued_at: Optional[str] = None) -> Dict[str, Any]:
    """Enregistre une émission si elle n'existe pas déjà ; ne réécrit jamais une émission existante.

    `per` : prévision par série et par jour telle que le service la publie (colonne `pred`, `h`).
    `quantiles` : niveaux étalonnés alignés sur `per` (absents = NaN, jamais 0).
    """
    origin = str(info.get("origin"))
    iid = issue_id(run["run_id"], dataset_version_id, origin, horizon, scenario)
    d = journal_dir(run_dir)
    meta_path = d / f"{iid}.json"
    if meta_path.exists() or f"{iid}.json" in _archived(run_dir)[0]:      # K1 : une émission archivée existe
        return {"issue_id": iid, "written": False}
    d.mkdir(parents=True, exist_ok=True)
    cols = [date_col, *series_cols, "h", "pred"]
    rows = per[cols + [c for c in ("unit", "fallback_method") if c in per.columns]].copy()
    rows[date_col] = pd.to_datetime(rows[date_col]).dt.strftime("%Y-%m-%d")
    q = quantiles or {}
    for name, a in zip(INTERVAL_COLS, (0.5, 0.1, 0.9, 0.025, 0.975)):
        v = q.get(a)
        rows[name] = np.asarray(v, float) if v is not None else np.nan
    meta = {
        "schema": SCHEMA, "issue_id": iid,
        "issued_at": issued_at or datetime.datetime.now().isoformat(timespec="seconds"),
        "origin": origin, "horizon": int(horizon), "scenario": scenario,
        "run_id": run["run_id"], "model": run.get("selected"),
        "trained_through": info.get("trained_through"),
        "dataset_version_id": dataset_version_id, "dataset_status": dataset_status,
        "evaluated_horizon": info.get("evaluated_horizon"),
        "abstained_series": list(info.get("abstained_series") or []),
        "units": (info.get("units") or {}).get("status"),
        "n_rows": int(len(rows)), "date_col": date_col, "series_cols": list(series_cols),
        "intervals": "étalonnés (validation)" if any(q.get(a) is not None for a in (0.1, 0.9)) else "non étalonnés",
    }
    # lignes d'abord, métadonnées ensuite : une émission sans métadonnées n'existe pas
    tmp_rows = d / f"{iid}.csv"
    _atomic_text(tmp_rows, rows.to_csv(index=False))
    _atomic_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=1, allow_nan=False))
    return {"issue_id": iid, "written": True}


def scan(run_dir: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Émissions lisibles, triées, et nombre de métadonnées illisibles (M04-L14, ML-52).

    Illisible = JSON invalide (écriture tronquée, disque), schéma inconnu, champs obligatoires absents ou lignes
    absentes. Une telle émission n'est jamais interprétée : elle est comptée, et la semaine retombe en rejeu.
    Les temporaires (`*.json.<pid>.tmp`) ne sont pas des métadonnées.
    """
    d = journal_dir(run_dir)
    if not d.exists():
        return [], 0
    out, bad = {}, 0
    for p in sorted(d.glob("*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            ok = _valid_meta(m, p.stem) and (d / f"{m['issue_id']}.csv").exists()
        except (OSError, ValueError):
            ok = False
        if ok:
            out[m["issue_id"]] = m
        else:
            bad += 1
    index, bad_archives = _archived(run_dir)            # K1 : émissions archivées, lues comme les libres
    bad += bad_archives
    for name, (zpath, files) in sorted(index.items()):
        stem = name[:-5]
        if not name.endswith(".json") or stem in out:      # libre et archivée (archivage interrompu) : une fois
            continue
        try:
            m = json.loads(_member(zpath, name, files[name]).decode("utf-8"))
            ok = _valid_meta(m, stem) and f"{stem}.csv" in files
        except (OSError, ValueError, zipfile.BadZipFile):
            ok = False
        if ok:
            out[stem] = m
        else:
            bad += 1
    return sorted(out.values(), key=lambda m: (m["origin"], m["issued_at"], m["issue_id"])), bad


def _valid_meta(m, stem: str) -> bool:
    return (isinstance(m, dict) and m.get("schema") == SCHEMA and all(k in m for k in _REQUIRED)
            and m["issue_id"] == stem)


def archive_dir(run_dir: Path) -> Path:
    return journal_dir(run_dir) / ARCHIVE_DIRNAME


def _manifest(zpath: Path) -> Dict[str, Dict[str, Any]]:
    """Manifeste vérifié d'une archive : schéma, noms admis (jamais de chemin), membres présents."""
    with zipfile.ZipFile(zpath) as z:
        man = json.loads(z.read(MANIFEST).decode("utf-8"))
        names = set(z.namelist())
    files = man.get("files") if isinstance(man, dict) else None
    if man.get("schema") != ARCHIVE_SCHEMA or not isinstance(files, dict) or not files:
        raise ValueError(f"{zpath.name} : manifeste invalide")
    for name, f in files.items():
        if not _MEMBER.match(str(name)) or name not in names or not isinstance(f, dict) \
                or not isinstance(f.get("sha256"), str) or not isinstance(f.get("size"), int):
            raise ValueError(f"{zpath.name} : membre non admis ou absent")
    if names - set(files) - {MANIFEST}:
        raise ValueError(f"{zpath.name} : membre hors manifeste")
    return files


def _archived(run_dir: Path) -> Tuple[Dict[str, Tuple[Path, Dict[str, Dict[str, Any]]]], int]:
    """{nom de membre : (archive, manifeste)} et nombre d'archives illisibles (comptées, jamais ignorées)."""
    a = archive_dir(run_dir)
    if not a.exists():
        return {}, 0
    index, bad = {}, 0
    for zpath in sorted(a.iterdir()):
        if zpath.is_dir() or zpath.name.endswith(".tmp"):
            continue
        try:
            if not _ARCHIVE.match(zpath.name):
                raise ValueError(f"{zpath.name} : nom d'archive non admis")
            files = _manifest(zpath)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            bad += 1
            continue
        for name in files:
            index.setdefault(name, (zpath, files))
    return index, bad


def _member(zpath: Path, name: str, expected: Dict[str, Any]) -> bytes:
    with zipfile.ZipFile(zpath) as z:
        data = z.read(name)
    if len(data) != expected["size"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"{zpath.name}/{name} : empreinte différente du manifeste (membre altéré)")
    return data


def _write_archive(target: Path, members: Dict[str, bytes]) -> None:
    """Écrit une archive dans un temporaire, la relit et vérifie chaque empreinte, puis la publie (os.replace)."""
    files = {n: {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)} for n, b in members.items()}
    man = {"schema": ARCHIVE_SCHEMA, "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "files": files}
    tmp = target.with_name(target.name + f".{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for n in sorted(members):
                z.writestr(n, members[n])
            z.writestr(MANIFEST, json.dumps(man, ensure_ascii=False, indent=1, sort_keys=True))
        got = _manifest(tmp)
        for n in members:
            _member(tmp, n, got[n])
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


class JournalBusy(RuntimeError):
    """Un autre archivage du même journal est en cours (verrou `.archive.lock`)."""


ARCHIVE_LOCK = ".journal-archive.lock"   # dans le dossier du run, hors du journal (jamais lu comme émission)
_ZIP_OVERHEAD = 120          # octets par membre (en-têtes locaux et répertoire central), estimation prudente


def _estimate(members: Dict[str, bytes]) -> int:
    """Taille estimée de l'archive (deflate niveau 9, membre par membre), sans rien écrire."""
    return sum(len(zlib.compress(b, 9)) + _ZIP_OVERHEAD + len(n) for n, b in members.items()) + 400


def archive(run_dir: Path, before, execute: bool = False) -> Dict[str, Any]:
    """Archive les émissions LIBRES d'origine strictement antérieure à `before` (simulation par défaut).

    Une archive par mois d'origine ; une archive existante n'est jamais réécrite (suffixe `-k`). Les fichiers
    libres (`.json` puis `.csv`) ne sont retirés qu'après publication et relecture vérifiée de l'archive, et
    après une seconde lecture des fichiers libres (écriture concurrente → mois annulé, tout reste en place).
    Renvoie le plan ou le bilan : inventaire des émissions, archives, octets avant, estimés et après."""
    if not execute:
        return _archive(run_dir, before, execute=False)
    d = journal_dir(run_dir)
    if not d.exists():
        return _archive(run_dir, before, execute=True)
    from src.workspace.jobs import _process_lock
    with _process_lock(Path(run_dir) / ARCHIVE_LOCK, blocking=False) as acquired:
        if not acquired:
            raise JournalBusy("Un autre archivage de ce journal est en cours : réessayez plus tard.")
        return _archive(run_dir, before, execute=True)


def _archive(run_dir: Path, before, execute: bool) -> Dict[str, Any]:
    d = journal_dir(run_dir)
    cut = pd.Timestamp(before)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    if d.exists():
        for p in sorted(d.glob("*.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                ok = _valid_meta(m, p.stem) and (d / f"{p.stem}.csv").exists()
            except (OSError, ValueError):
                ok = False
            if ok and pd.Timestamp(m["origin"]) < cut:
                groups.setdefault(pd.Timestamp(m["origin"]).strftime("%Y-%m"), []).append(m)
    out: Dict[str, Any] = {"executed": bool(execute), "before": str(cut.date()), "issues": 0, "archives": [],
                           "bytes_loose": 0, "bytes_archive_estimate": 0, "bytes_archived": 0, "conflicts": 0}
    for month, metas in sorted(groups.items()):
        stems = [m["issue_id"] for m in metas]
        members = {}
        for s in stems:
            for ext in ("json", "csv"):
                members[f"{s}.{ext}"] = (d / f"{s}.{ext}").read_bytes()
        digests = {n: hashlib.sha256(b).hexdigest() for n, b in members.items()}
        loose = sum(len(b) for b in members.values())
        estimate = _estimate(members)
        out["issues"] += len(stems)
        out["bytes_loose"] += loose
        out["bytes_archive_estimate"] += estimate
        entry = {"month": month, "issues": len(stems), "bytes_loose": loose, "bytes_archive_estimate": estimate,
                 "archive": None, "status": "simulation" if not execute else None,
                 "inventory": [{"issue_id": m["issue_id"], "origin": m["origin"], "issued_at": m["issued_at"],
                                "model": m.get("model"), "bytes": len(members[f"{m['issue_id']}.json"])
                                + len(members[f"{m['issue_id']}.csv"])} for m in metas]}
        if execute:
            a = archive_dir(run_dir)
            a.mkdir(parents=True, exist_ok=True)
            k, target = 0, a / f"{month}.zip"
            while target.exists():
                k += 1
                target = a / f"{month}-{k}.zip"
            _write_archive(target, members)
            files = _manifest(target)
            for n in members:
                _member(target, n, files[n])
            # lot D : seconde lecture des fichiers libres ; un écart (écriture concurrente) annule ce mois
            changed = []
            for n, h in digests.items():
                try:
                    same = hashlib.sha256((d / n).read_bytes()).hexdigest() == h
                except OSError:
                    same = False
                if not same:
                    changed.append(n)
            if changed:
                target.unlink()
                entry.update(status="conflit", conflict_files=sorted(changed))
                out["conflicts"] += 1
                out["archives"].append(entry)
                continue
            for s in stems:                     # métadonnées d'abord : une ligne orpheline n'est pas une émission
                (d / f"{s}.json").unlink()
                (d / f"{s}.csv").unlink()
            entry.update(archive=target.name, bytes_archived=target.stat().st_size, status="archivé")
            out["bytes_archived"] += entry["bytes_archived"]
        out["archives"].append(entry)
    out["bytes_recoverable_estimate"] = max(0, out["bytes_loose"] - out["bytes_archive_estimate"])
    return out


def issues(run_dir: Path) -> List[Dict[str, Any]]:
    return scan(run_dir)[0]


def load_rows(run_dir: Path, meta: Dict[str, Any]) -> pd.DataFrame:
    loose = journal_dir(run_dir) / f"{meta['issue_id']}.csv"
    if loose.exists():
        src = loose
    else:                                       # K1 : émission archivée, empreinte vérifiée à chaque lecture
        index, _ = _archived(run_dir)
        name = f"{meta['issue_id']}.csv"
        if name not in index:
            raise FileNotFoundError(f"lignes de l'émission {meta['issue_id']} introuvables")
        zpath, files = index[name]
        src = io.BytesIO(_member(zpath, name, files[name]))
    rows = pd.read_csv(src, dtype={c: str for c in meta["series_cols"]})
    rows[meta["date_col"]] = pd.to_datetime(rows[meta["date_col"]])
    return rows


def actuals(run_dir: Path, meta: Dict[str, Any], history: pd.DataFrame, target: str,
            dataset_version_id: Optional[str]) -> pd.DataFrame:
    """Réels des lignes journalisées : initial (figé à la première lecture) et actuel (peut être corrigé).

    Renvoie une ligne par ligne journalisée : `y_initial`, `version_initial`, `y_current`, `corrected`.
    Un réel inconnu (jour absent ou NaN) reste NaN : jamais 0.
    """
    D, S = meta["date_col"], meta["series_cols"]
    rows = load_rows(run_dir, meta)
    h = history[[D, *S, target]].copy()
    h[D] = pd.to_datetime(h[D])
    for c in S:
        h[c] = h[c].astype(str)
    h = h.groupby([D, *S], as_index=False)[target].sum(min_count=1)
    cur = rows.merge(h.rename(columns={target: "y_current"}), on=[D, *S], how="left")
    path = journal_dir(run_dir) / f"{meta['issue_id']}.actuals.csv"
    if path.exists():
        init = pd.read_csv(path, dtype={c: str for c in S})
        init[D] = pd.to_datetime(init[D])
    else:
        init = pd.DataFrame(columns=[D, *S, "y_initial", "version_initial"])
    cur = cur.merge(init, on=[D, *S], how="left")
    new = cur["y_initial"].isna() & cur["y_current"].notna()
    if new.any():
        add = cur.loc[new, [D, *S, "y_current"]].rename(columns={"y_current": "y_initial"})
        add["version_initial"] = dataset_version_id or "non_versionne"
        merged = pd.concat([init, add], ignore_index=True) if len(init) else add.reset_index(drop=True)
        out = merged.assign(**{D: pd.to_datetime(merged[D]).dt.strftime("%Y-%m-%d")})
        _atomic_text(path, out.to_csv(index=False))
        cur.loc[new, "y_initial"] = cur.loc[new, "y_current"]
        cur.loc[new, "version_initial"] = add["version_initial"].to_numpy()
    yi, yc = cur["y_initial"].astype(float), cur["y_current"].astype(float)
    cur["corrected"] = yi.notna() & ~np.isclose(yi.fillna(0), yc.fillna(np.inf), rtol=0, atol=1e-9)
    return cur
