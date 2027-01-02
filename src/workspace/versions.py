"""Stockage versionné d'un espace : sources brutes immuables, versions de données, pointeur actif (M03-L06).

Arborescence (sous le dossier de l'espace, à côté des vues historiques) ::

    raw/<sha[:2]>/<sha256>          octets EXACTS de chaque fichier reçu, en lecture seule, dédupliqués
                                    dans l'espace (jamais entre espaces ni entre organisations)
    imports/<import_id>/manifest.json
                                    un événement d'import : sources brutes (nom affiché, format, taille,
                                    empreinte, provenance), sources logiques (archives, feuilles), profil de
                                    lecture, MappingSpec, plan d'assemblage, décisions, auteur et date
    datasets/<dataset_version_id>/  une version de données, IMMUABLE une fois publiée :
        manifest.json               identité fonctionnelle, fichiers et empreintes, découpages, audit
        sales_daily.csv.gz          table normalisée complète (CSV gzip déterministe)
        splits/<découpage>.csv.gz   train / validation / test tels que l'entraînement les lit
        metadata/                   rapports de l'import (qualité, quarantaine, assemblage, libellés),
                                    configuration générée, métadonnées d'import de workspace.json
    datasets/current.json           pointeur vers la version active (écrit par la transaction ING-05)
    datasets/audit.jsonl            événements d'activation (import, retour arrière, initialisation)
    datasets/protected.json         versions protégées explicitement par l'utilisateur

Les fichiers historiques (`data/original`, `data/sources` + `checksums.json`, `quality.json`,
`data_quality.json`, `quarantine.csv`, `assembly.json`, `assembly_set_aside.csv`, `labels.json`,
`pipeline.yaml`, `workspace.json`, `upload/`) deviennent des **vues de compatibilité** de la version active :
elles sont produites à partir d'elle et publiées DANS LA MÊME transaction que le pointeur (publish.py).
`lineage()` vérifie qu'elles concordent avec la version pointée (empreintes des découpages).

Identité. `dataset_version_id` = « dsv- » + 24 premiers caractères hexadécimaux du SHA-256 du JSON canonique
des entrées FONCTIONNELLES (sources brutes, MappingSpec, plan d'assemblage, politique et décisions qualité,
choix d'import, empreinte exacte des données `canonical-v2`, découpages, granularité, versions du code de
transformation et des algorithmes). Ni date, ni auteur, ni identifiant d'événement : deux traitements
fonctionnellement identiques donnent la même version (elle est alors réactivée, pas recopiée).

Lecture cohérente. `stable_read` encadre une lecture par la « génération » de l'espace (journal de
publication présent, empreinte du pointeur et de workspace.json) : si une publication a commencé ou s'est
terminée pendant la lecture, la lecture est refaite, puis refusée (`PublicationInProgress`) après quelques
essais. L'entraînement, lui, lit sous le verrou d'opération de l'espace.
"""
from __future__ import annotations

import datetime
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

STORAGE_LAYOUT = "horizon.workspace-storage/1.0"
MANIFEST_SCHEMA = "horizon.dataset-version/1.0"
IMPORT_SCHEMA = "horizon.import/1.0"
POINTER_SCHEMA = "horizon.dataset-pointer/1.0"
TRANSFORM_VERSION = "m03-l07.1"
IDENTITY_ALGORITHM = "sha256/json-canonical-v1"

RAW_DIR = "raw"
IMPORTS_DIR = "imports"
DATASETS_DIR = "datasets"
CURRENT = "datasets/current.json"
AUDIT = "datasets/audit.jsonl"
PROTECTED = "datasets/protected.json"
SPLITS = ("train", "validation", "test")
DEFAULT_RETENTION = 5

VERSION_RE = re.compile(r"^dsv-[0-9a-f]{24}$")
IMPORT_RE = re.compile(r"^imp-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# fichiers de rapport d'un import : nom dans l'espace (vue) = nom sous metadata/ dans la version
REPORT_FILES = ("quality.json", "data_quality.json", "quarantine.csv", "assembly.json",
                "assembly_set_aside.csv", "labels.json")
# champs de workspace.json qui décrivent l'import (le reste — nom, création… — appartient à l'espace)
IMPORT_META_FIELDS = ("mapping", "missing_days", "holidays", "upload", "upload_kind", "plan", "stats", "notes",
                      "proposed_exclusions", "proposed_unreliable", "reading", "mapping_spec", "quality_policy",
                      "sources", "dataset_version_id", "import_id")


class VersionError(RuntimeError):
    """Erreur structurée du stockage versionné : `code` stable, message compréhensible, détails sans chemin."""

    def __init__(self, code: str, message: str, details: Optional[Any] = None):
        super().__init__(message)
        self.code = code
        self.details = details


class PublicationInProgress(VersionError):
    def __init__(self):
        super().__init__("publication_in_progress",
                         "Une nouvelle version des données est en cours de publication : réessayez dans un instant.")


# --------------------------------------------------------------------------- outils
def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    # microsecondes : l'ordre de création des versions (rétention « N plus récentes ») ne dépend jamais
    # d'un départage arbitraire entre deux versions créées dans la même seconde
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds")


def _read_only(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def _writable(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass


def gzip_bytes(data: bytes) -> bytes:
    """Compression déterministe (date et nom de fichier neutres) : mêmes octets → même archive."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=6) as gz:
        gz.write(data)
    return buf.getvalue()


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def safe_path(ws_path: Path, relative: str) -> Path:
    """Chemin SOUS l'espace, sans lien symbolique ni jonction sur le trajet (un dossier remplacé par une
    redirection est refusé, jamais suivi)."""
    root = Path(ws_path)
    rel = Path(relative)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        raise VersionError("unsafe_path", "Chemin de stockage refusé.")
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(current)):
            raise VersionError("unsafe_path", "Un dossier du stockage a été remplacé par un lien : opération refusée.")
    try:
        real_root = root.resolve()
        if current.exists() and current.resolve() != real_root.joinpath(*rel.parts):
            raise VersionError("unsafe_path", "Un dossier du stockage pointe hors de l'espace : opération refusée.")
    except OSError as exc:
        raise VersionError("unsafe_path", "Chemin de stockage illisible.") from exc
    return current


# --------------------------------------------------------------------------- sources brutes
def blob_relative(sha: str) -> str:
    if not SHA_RE.fullmatch(sha or ""):
        raise VersionError("invalid_blob", "Empreinte de source invalide.")
    return f"{RAW_DIR}/{sha[:2]}/{sha}"


def stage_blob(ws_path: Path, stage_root: Path, source: Any) -> Dict[str, Any]:
    """Range les octets EXACTS d'une source (chemin ou bytes) dans le stockage brut de l'espace.

    Le blob est préparé sous `stage_root` (publié par la transaction de l'import) ; s'il existe déjà dans
    l'espace (même contenu), il est réutilisé après vérification de son empreinte. Renvoie
    {sha256, size, relative, new}."""
    incoming = Path(stage_root) / RAW_DIR / f".incoming-{uuid.uuid4().hex}"
    incoming.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with open(incoming, "wb") as out:
        if isinstance(source, (bytes, bytearray)):
            h.update(source)
            out.write(source)
            size = len(source)
        else:
            with open(source, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
        out.flush()
        os.fsync(out.fileno())
    sha = h.hexdigest()
    rel = blob_relative(sha)
    existing = Path(ws_path) / rel
    staged = Path(stage_root) / rel
    if existing.exists():
        incoming.unlink()
        safe_path(ws_path, rel)
        if existing.stat().st_size != size or sha256_file(existing) != sha:
            raise VersionError("raw_blob_corrupted",
                               "Une source déjà conservée dans cet espace est altérée : import refusé.",
                               {"sha256": sha})
        return {"sha256": sha, "size": size, "relative": rel, "new": False}
    if staged.exists():
        incoming.unlink()
    else:
        staged.parent.mkdir(parents=True, exist_ok=True)
        os.replace(incoming, staged)
        _read_only(staged)
    return {"sha256": sha, "size": size, "relative": rel, "new": True}


def verify_blob(ws_path: Path, sha: str) -> Optional[str]:
    try:
        path = safe_path(ws_path, blob_relative(sha))
    except VersionError as exc:
        return exc.code
    if not path.is_file():
        return "raw_blob_missing"
    if sha256_file(path) != sha:
        return "raw_blob_corrupted"
    return None


# --------------------------------------------------------------------------- versions
def _strict_json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1, sort_keys=True).encode("utf-8")


def compute_identity(inputs: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
    from src.ingestion.ids import FINGERPRINT_VERSION
    identity = {"schema": MANIFEST_SCHEMA, "transform_version": TRANSFORM_VERSION,
                "data_fingerprint_format": FINGERPRINT_VERSION, **inputs}
    digest = sha256_bytes(canonical_json(identity))
    return "dsv-" + digest[:24], identity, digest


def write_version(stage_root: Path, *, identity_inputs: Dict[str, Any], sales_csv: bytes,
                  splits: Dict[str, Dict[str, Any]], metadata: Dict[str, bytes], summary: Dict[str, Any],
                  audit: Dict[str, Any], compressed: Optional[Dict[str, bytes]] = None) -> Tuple[str, Dict[str, Any]]:
    """Écrit une version complète sous `stage_root/datasets/<id>/` (préparation, avant publication).

    `splits` : {découpage: {"bytes": CSV, "period": [début, fin], "rows": n}}.
    `metadata` : {nom: octets} (rapports, configuration générée, métadonnées d'import)."""
    vid, identity, digest = compute_identity(identity_inputs)
    root = Path(stage_root) / DATASETS_DIR / vid
    files: Dict[str, Dict[str, Any]] = {}

    def put(rel: str, data: bytes, compressed: bool = False) -> None:
        stored = gzip_bytes(data) if compressed else data
        _write_bytes(root / rel, stored)
        files[rel] = {"sha256": sha256_bytes(stored), "size": len(stored)}
        if compressed:
            files[rel].update(content_sha256=sha256_bytes(data), content_size=len(data))

    put("sales_daily.csv.gz", sales_csv, compressed=True)
    split_doc = {}
    for name in SPLITS:
        part = splits[name]
        put(f"splits/{name}.csv.gz", part["bytes"], compressed=True)
        split_doc[name] = {"file": f"splits/{name}.csv.gz", "content_sha256": sha256_bytes(part["bytes"]),
                           "rows": part.get("rows"), "period": part.get("period")}
    for name, data in sorted(metadata.items()):
        put(f"metadata/{name}", data)
    for name, data in sorted((compressed or {}).items()):     # M03-L07 : empreintes série × mois (gzip)
        put(f"metadata/{name}", data, compressed=True)
    manifest = {"schema": MANIFEST_SCHEMA, "storage_layout": STORAGE_LAYOUT, "dataset_version_id": vid,
                "identity": {"algorithm": IDENTITY_ALGORITHM, "sha256": digest, "inputs": identity},
                "summary": summary, "splits": split_doc, "files": files,
                "audit": {**audit, "note": "informations d'audit : hors identité de la version"}}
    _write_bytes(root / "manifest.json", _strict_json(manifest))
    for path in root.rglob("*"):
        if path.is_file():
            _read_only(path)
    return vid, manifest


def load_manifest(ws_path: Path, vid: str) -> Dict[str, Any]:
    if not VERSION_RE.fullmatch(vid or ""):
        raise VersionError("invalid_version", "Identifiant de version invalide.")
    path = safe_path(ws_path, f"{DATASETS_DIR}/{vid}/manifest.json")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise VersionError("version_missing", "Version de données introuvable.") from exc
    except (OSError, ValueError) as exc:
        raise VersionError("manifest_unreadable", "Manifeste de version illisible.") from exc
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA or doc.get("dataset_version_id") != vid:
        raise VersionError("manifest_invalid", "Manifeste de version invalide.")
    return doc


def manifest_sha(ws_path: Path, vid: str) -> str:
    return sha256_file(safe_path(ws_path, f"{DATASETS_DIR}/{vid}/manifest.json"))


def verify_version(ws_path: Path, vid: str, *, deep: bool = True) -> List[Dict[str, str]]:
    """Problèmes d'intégrité d'une version (liste vide = intègre) : manifeste, identité recalculée,
    empreinte de chaque fichier, sources brutes (présence et empreinte)."""
    try:
        manifest = load_manifest(ws_path, vid)
    except VersionError as exc:
        return [{"code": exc.code, "item": "manifest.json"}]
    problems: List[Dict[str, str]] = []
    ident = manifest.get("identity") or {}
    if sha256_bytes(canonical_json(ident.get("inputs"))) != ident.get("sha256") \
            or "dsv-" + str(ident.get("sha256"))[:24] != vid:
        problems.append({"code": "identity_mismatch", "item": "manifest.json"})
    root = Path(ws_path) / DATASETS_DIR / vid
    for rel, info in sorted((manifest.get("files") or {}).items()):
        try:
            path = safe_path(ws_path, f"{DATASETS_DIR}/{vid}/{rel}")
        except VersionError as exc:
            problems.append({"code": exc.code, "item": rel})
            continue
        if not path.is_file():
            problems.append({"code": "file_missing", "item": rel})
        elif deep and sha256_file(path) != info.get("sha256"):
            problems.append({"code": "file_corrupted", "item": rel})
    listed = set(manifest.get("files") or {}) | {"manifest.json"}
    for path in root.rglob("*"):
        if path.is_file() and path.relative_to(root).as_posix() not in listed:
            problems.append({"code": "unexpected_file", "item": path.relative_to(root).as_posix()})
    if deep:
        for sha in sorted(version_blobs(manifest)):
            code = verify_blob(ws_path, sha)
            if code:
                problems.append({"code": code, "item": sha[:12]})
    return problems


def version_blobs(manifest: Dict[str, Any]) -> set:
    """Empreintes des sources brutes d'une version : citées par l'identité (versions L06) ou par le résumé
    (versions L07, dont l'identité est le CONTENU métier et ne cite plus les octets déposés)."""
    shas = set((manifest.get("identity") or {}).get("inputs", {}).get("raw_sources") or [])
    shas |= {str(s.get("sha256")) for s in ((manifest.get("summary") or {}).get("sources") or [])
             if SHA_RE.fullmatch(str(s.get("sha256")))}
    return shas


def read_version_file(ws_path: Path, vid: str, rel: str, manifest: Optional[Dict[str, Any]] = None) -> bytes:
    """Octets d'un fichier de version, empreinte VÉRIFIÉE ; contenu décompressé pour un .gz."""
    manifest = manifest or load_manifest(ws_path, vid)
    info = (manifest.get("files") or {}).get(rel)
    if info is None:
        raise VersionError("file_missing", "Fichier absent de la version.", {"item": rel})
    data = safe_path(ws_path, f"{DATASETS_DIR}/{vid}/{rel}").read_bytes()
    if sha256_bytes(data) != info["sha256"]:
        raise VersionError("version_corrupted", "Version de données altérée : lecture refusée.", {"item": rel})
    if rel.endswith(".gz"):
        data = gzip.decompress(data)
        if sha256_bytes(data) != info.get("content_sha256"):
            raise VersionError("version_corrupted", "Version de données altérée : lecture refusée.", {"item": rel})
    return data


# --------------------------------------------------------------------------- pointeur et audit
def pointer_document(vid: str, manifest_sha256: str, *, actor: str, reason: str,
                     previous: Optional[str], mode: Optional[str] = None,
                     import_id: Optional[str] = None) -> Dict[str, Any]:
    doc = {"schema": POINTER_SCHEMA, "dataset_version_id": vid, "manifest_sha256": manifest_sha256,
           "event_id": uuid.uuid4().hex, "activated_at": _now(), "actor": actor or "", "reason": reason,
           "previous": previous}
    if mode is not None:                   # M03-L07 : lignée de l'événement (ajout, correction, remplacement)
        doc["mode"] = mode
    if import_id is not None:
        doc["import_id"] = import_id
    return doc


def read_current(ws_path: Path) -> Optional[Dict[str, Any]]:
    """Pointeur actif, ou None (espace non versionné). Pointeur illisible ou invalide : erreur, jamais de
    version choisie au hasard."""
    path = Path(ws_path) / CURRENT
    if not path.exists() and not path.is_symlink():
        return None
    try:
        safe_path(ws_path, CURRENT)
        doc = json.loads(path.read_text(encoding="utf-8"))
    except VersionError:
        raise
    except (OSError, ValueError) as exc:
        raise VersionError("pointer_unreadable", "Le pointeur de version active est illisible.") from exc
    if not isinstance(doc, dict) or doc.get("schema") != POINTER_SCHEMA \
            or not VERSION_RE.fullmatch(str(doc.get("dataset_version_id"))) \
            or not SHA_RE.fullmatch(str(doc.get("manifest_sha256"))):
        raise VersionError("pointer_invalid", "Le pointeur de version active est invalide.")
    return doc


def write_pointer(stage_root: Path, pointer: Dict[str, Any]) -> None:
    _write_bytes(Path(stage_root) / CURRENT, _strict_json(pointer))


def append_audit(ws_path: Path, event: Dict[str, Any]) -> None:
    path = Path(ws_path) / AUDIT
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def audit_events(ws_path: Path) -> List[Dict[str, Any]]:
    path = Path(ws_path) / AUDIT
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue                          # ligne tronquée par un arrêt brutal : ignorée, jamais réécrite
    return out


def recover_audit(ws_path: Path) -> bool:
    """Après un arrêt entre la validation et l'écriture de l'audit : l'événement du pointeur est ajouté."""
    try:
        cur = read_current(ws_path)
    except VersionError:
        return False
    if cur is None:
        return False
    if any(e.get("event_id") == cur["event_id"] for e in audit_events(ws_path)):
        return False
    append_audit(ws_path, {**cur, "recovered": True})
    return True


# --------------------------------------------------------------------------- lecture cohérente
def _digest_or_none(path: Path) -> Optional[str]:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError:
        return None


def generation(ws_path: Path) -> Tuple[bool, Optional[str], Optional[str]]:
    ws_path = Path(ws_path)
    from src.workspace.publish import JOURNAL
    return ((ws_path / JOURNAL).exists(), _digest_or_none(ws_path / CURRENT),
            _digest_or_none(ws_path / "workspace.json"))


def stable_read(ws_path: Path, fn: Callable[[], Any], *, attempts: int = 8, pause: float = 0.05,
                on_retry: Optional[Callable[[], None]] = None) -> Any:
    """Exécute `fn` (lecture de plusieurs fichiers) et ne rend son résultat que si aucune publication n'a
    commencé ni abouti pendant la lecture. Sinon : nouvel essai, puis `PublicationInProgress`."""
    for attempt in range(attempts):
        before = generation(ws_path)
        if before[0]:
            time.sleep(pause * (attempt + 1))
            continue
        error: Optional[BaseException] = None
        result = None
        try:
            result = fn()
        except Exception as exc:          # noqa: BLE001 — une lecture pendant la bascule peut échouer
            error = exc
        if generation(ws_path) == before:
            if error is not None:
                raise error
            return result
        if on_retry is not None:
            on_retry()
        time.sleep(pause * (attempt + 1))
    raise PublicationInProgress()


# --------------------------------------------------------------------------- lignée
def _checksums(ws_path: Path) -> Optional[Dict[str, str]]:
    try:
        return json.loads((Path(ws_path) / "data" / "sources" / "checksums.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def lineage(ws_path: Path) -> Dict[str, Any]:
    """Version active et concordance des vues historiques avec elle.

    status : « versioned » (pointeur valide), « unversioned » (espace antérieur à L06, jamais initialisé),
    « corrupted » (pointeur ou manifeste invalide). `view_consistent` : les découpages lus par
    l'entraînement sont exactement ceux de la version."""
    try:
        cur = read_current(ws_path)
    except VersionError as exc:
        return {"status": "corrupted", "dataset_version_id": None, "error": exc.code}
    if cur is None:
        return {"status": "unversioned", "dataset_version_id": None}
    vid = cur["dataset_version_id"]
    try:
        manifest = load_manifest(ws_path, vid)
        if manifest_sha(ws_path, vid) != cur["manifest_sha256"]:
            raise VersionError("manifest_mismatch", "Le manifeste de la version active a changé.")
    except VersionError as exc:
        return {"status": "corrupted", "dataset_version_id": vid, "error": exc.code}
    sums = _checksums(ws_path) or {}
    consistent = all(sums.get(f"{s}.csv") == manifest["splits"][s]["content_sha256"] for s in SPLITS)
    return {"status": "versioned", "dataset_version_id": vid, "manifest_sha256": cur["manifest_sha256"],
            "kind": (manifest.get("summary") or {}).get("kind"), "view_consistent": consistent,
            "event_id": cur["event_id"]}


def lineage_for_config(config_path: Path) -> Dict[str, Any]:
    from src.workspace.paths import workspace_root_for_config
    root = workspace_root_for_config(Path(config_path))
    if root is None:
        return {"status": "external", "dataset_version_id": None}
    return lineage(root)


def require_consistent(ws_path: Path) -> Optional[str]:
    """Pour l'entraînement : version active si l'espace est versionné ET ses vues concordent, None si
    l'espace n'est pas versionné ; sinon refus explicite."""
    info = lineage(ws_path)
    if info["status"] == "unversioned":
        return None
    if info["status"] != "versioned":
        raise VersionError("version_corrupted", "La version de données active est illisible ou altérée.",
                           {"error": info.get("error")})
    if not info["view_consistent"]:
        raise VersionError("view_inconsistent",
                           "Les données de travail ne correspondent plus à la version active.")
    return info["dataset_version_id"]


def training_lineage(config_path: Path) -> Dict[str, Any]:
    """Lignée enregistrée dans run.json (M03-L06) : version active vérifiée au moment de l'entraînement.
    Un espace non versionné ou hors espace renvoie dataset_version_id=None (jamais une version inventée)."""
    from src.workspace.paths import workspace_root_for_config
    root = workspace_root_for_config(Path(config_path))
    config_sha = sha256_file(Path(config_path)) if Path(config_path).is_file() else None
    if root is None:
        return {"dataset_version_id": None, "data_lineage": {"status": "external"}, "config_sha256": config_sha}
    vid = require_consistent(root)
    if vid is None:
        return {"dataset_version_id": None, "data_lineage": {"status": "unversioned"}, "config_sha256": config_sha}
    cur = read_current(root) or {}
    manifest = load_manifest(root, vid)
    settings_file = root / "settings.yaml"
    return {"dataset_version_id": vid,
            "data_lineage": {"status": "versioned", "manifest_sha256": cur.get("manifest_sha256"),
                             "pointer_event_id": cur.get("event_id"),
                             "kind": (manifest.get("summary") or {}).get("kind"),
                             "identity_sha256": (manifest.get("identity") or {}).get("sha256"),
                             "settings_sha256": sha256_file(settings_file) if settings_file.is_file() else None},
            "config_sha256": config_sha}


def require_run_version(config_path: Path, run: Dict[str, Any]) -> None:
    """Refuse de poursuivre (test, production, reprise) un run lié à une autre version que la version active.
    Un run antérieur à L06 (sans clé dataset_version_id) reste « historique » : seules ses empreintes de
    fichiers le protègent (data_checksums), on ne lui attribue aucune version."""
    if "dataset_version_id" not in run:
        return
    current = training_lineage(config_path)["dataset_version_id"]
    if run["dataset_version_id"] != current:
        raise VersionError("dataset_version_changed",
                           f"La version de données active ({current or 'aucune'}) n'est pas celle de ce run "
                           f"({run['dataset_version_id'] or 'aucune'}) : poursuite refusée, relancez un "
                           "entraînement.")


# --------------------------------------------------------------------------- consultation
def _runs(ws_path: Path) -> List[Dict[str, Any]]:
    from src.models.published import is_published
    out = []
    runs_dir = Path(ws_path) / "runs"
    if not runs_dir.is_dir():
        return out
    for run in sorted(runs_dir.iterdir()):
        try:
            doc = json.loads((run / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"run_id": run.name, "dataset_version_id": doc.get("dataset_version_id"),
                    "lineage": "versioned" if doc.get("dataset_version_id") else "historical",
                    "stage": doc.get("stage"), "selected": doc.get("selected"),
                    "production": is_published(run, doc), "created_at": doc.get("created_at")})
    return out


def protected_versions(ws_path: Path) -> List[str]:
    try:
        doc = json.loads((Path(ws_path) / PROTECTED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [v for v in doc.get("versions", []) if isinstance(v, str) and VERSION_RE.fullmatch(v)]


def version_ids(ws_path: Path) -> List[str]:
    root = Path(ws_path) / DATASETS_DIR
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and VERSION_RE.fullmatch(p.name))


def describe(ws_path: Path, vid: str, manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    manifest = manifest or load_manifest(ws_path, vid)
    s = manifest.get("summary") or {}
    inputs = (manifest.get("identity") or {}).get("inputs") or {}
    return {"dataset_version_id": vid, "kind": s.get("kind"), "created_at": (manifest.get("audit") or {}).get(
        "created_at"), "import_id": (manifest.get("audit") or {}).get("import_id"), "rows": s.get("rows"),
        "series": s.get("series"), "period": s.get("period"), "sources": s.get("sources") or [],
        "mapping_fingerprint": inputs.get("mapping_fingerprint"),
        "assembly_plan_fingerprint": inputs.get("assembly_plan_fingerprint"),
        "quality": s.get("quality"), "lineage_note": s.get("lineage_note")}


def list_versions(ws_path: Path, *, deep: bool = False) -> Dict[str, Any]:
    """Versions disponibles (récentes d'abord), version active, modèles liés, intégrité et disponibilité du
    retour arrière. Aucun chemin interne n'est exposé."""
    info = lineage(ws_path)
    current = info.get("dataset_version_id")
    runs = _runs(ws_path)
    protected = set(protected_versions(ws_path))
    versions = []
    for vid in version_ids(ws_path):
        try:
            item = describe(ws_path, vid)
        except VersionError as exc:
            item = {"dataset_version_id": vid, "error": exc.code}
        problems = verify_version(ws_path, vid, deep=deep)
        item.update(current=vid == current, protected=vid in protected,
                    integrity="ok" if not problems else "corrupted", problems=[p["code"] for p in problems][:10],
                    models=[r["run_id"] for r in runs if r["dataset_version_id"] == vid])
        item["can_restore"] = item["integrity"] == "ok" and not item["current"]
        versions.append(item)
    versions.sort(key=lambda v: (v.get("created_at") or "", v["dataset_version_id"]), reverse=True)
    return {"current": current, "status": info["status"], "view_consistent": info.get("view_consistent"),
            "versions": versions, "historical_models": [r["run_id"] for r in runs if not r["dataset_version_id"]],
            "models": runs}


def diff(ws_path: Path, a: str, b: str) -> Dict[str, Any]:
    da, db = describe(ws_path, a), describe(ws_path, b)
    changes = {}
    for key in ("rows", "series", "period", "mapping_fingerprint", "assembly_plan_fingerprint", "kind"):
        if da.get(key) != db.get(key):
            changes[key] = {"from": da.get(key), "to": db.get(key)}
    sa = {s.get("sha256"): s.get("name") for s in da["sources"]}
    sb = {s.get("sha256"): s.get("name") for s in db["sources"]}
    return {"from": a, "to": b, "changes": changes,
            "sources_added": [sb[k] for k in sb if k not in sa], "sources_removed": [sa[k] for k in sa if k not in sb]}


# --------------------------------------------------------------------------- rétention (inventaire seul)
def retention_limit() -> int:
    try:
        value = int(os.environ.get("HORIZON_DATASET_RETENTION", DEFAULT_RETENTION))
    except ValueError:
        value = DEFAULT_RETENTION
    return max(1, min(value, 1000))


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def retention_report(ws_path: Path, *, keep: Optional[int] = None, active_versions: Iterable[str] = ()
                     ) -> Dict[str, Any]:
    """Inventaire de rétention (simulation, AUCUNE suppression) : versions protégées et pourquoi, taille
    réelle des données uniques (blobs dédupliqués comptés une fois), espace que libérerait une purge des
    versions candidates. Une purge future devra refaire ces contrôles sous le verrou, juste avant d'agir."""
    ws_path = Path(ws_path)
    keep = keep or retention_limit()
    info = lineage(ws_path)
    runs = _runs(ws_path)
    protected = set(protected_versions(ws_path))
    active = set(active_versions)
    ids = version_ids(ws_path)
    created = {}
    blobs_of: Dict[str, set] = {}
    for vid in ids:
        try:
            m = load_manifest(ws_path, vid)
            created[vid] = (m.get("audit") or {}).get("created_at") or ""
            blobs_of[vid] = version_blobs(m)
        except VersionError:
            created[vid], blobs_of[vid] = "", set()
    recent = sorted(ids, key=lambda v: (created[v], v), reverse=True)[:keep]
    rows = []
    for vid in ids:
        reasons = []
        if vid == info.get("dataset_version_id"):
            reasons.append("active")
        if any(r["dataset_version_id"] == vid for r in runs):
            reasons.append("referenced_by_model")
        if vid in active:
            reasons.append("used_by_operation")
        if vid in protected:
            reasons.append("protected")
        if vid in recent:
            reasons.append("recent")
        rows.append({"dataset_version_id": vid, "created_at": created[vid], "protected_reasons": reasons,
                     "candidate": not reasons, "size_bytes": _dir_size(ws_path / DATASETS_DIR / vid)})
    kept_blobs = set().union(*[blobs_of[r["dataset_version_id"]] for r in rows if not r["candidate"]]) \
        if rows else set()
    all_referenced = set().union(*blobs_of.values()) if blobs_of else set()
    blob_sizes = {}
    raw = ws_path / RAW_DIR
    if raw.is_dir():
        for p in raw.glob("*/*"):
            if p.is_file() and SHA_RE.fullmatch(p.name):
                blob_sizes[p.name] = p.stat().st_size
    reclaim_blobs = (all_referenced - kept_blobs) & set(blob_sizes)
    unreferenced = sorted(set(blob_sizes) - all_referenced)
    return {"keep": keep, "dry_run": True, "deleted": [], "versions": rows,
            "unique_bytes": {"versions": sum(r["size_bytes"] for r in rows), "raw": sum(blob_sizes.values())},
            "raw_blobs": len(blob_sizes), "raw_blobs_not_in_any_version": len(unreferenced),
            "reclaimable_bytes_if_purged": sum(r["size_bytes"] for r in rows if r["candidate"])
            + sum(blob_sizes[b] for b in reclaim_blobs),
            "note": "Simulation : aucune version métier n'est supprimée en L06."}


# --------------------------------------------------------------------------- espace disque
def ensure_space(ws_path: Path, needed_bytes: int, *, margin: int = 64 << 20) -> None:
    """Refuse de commencer une publication qui épuiserait le disque (besoin temporaire compris)."""
    try:
        free = shutil.disk_usage(Path(ws_path)).free
    except OSError:
        return
    if free < needed_bytes + margin:
        raise VersionError("storage_full", "Espace disque insuffisant pour publier cette version en sécurité.",
                           {"needed_bytes": int(needed_bytes), "free_bytes": int(free)})
