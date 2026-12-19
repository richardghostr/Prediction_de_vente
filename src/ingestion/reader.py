"""Lecteur unifié des fichiers déposés (lot M03-L02) : un seul chemin pour l'aperçu, l'import et les archives.

Étapes séparées, dans cet ordre :

1. **format** — CSV/texte ici ; Excel et ZIP passent par `assemble` (protections du module 02) ;
2. **encodage** — `encoding.detect` : décidé et vérifié sur tout le fichier, jamais de remplacement ;
3. **dialecte** — séparateur (`;` `,` tabulation `|`) choisi sur plusieurs enregistrements, guillemets
   doublés, champs multilignes, fins de ligne LF/CRLF ;
4. **en-têtes** — lignes vides et lignes de titre initiales sautées et comptées, en-têtes vides nommés
   `colonne_N`, doublons suffixés `_2` — chaque renommage est un diagnostic visible ;
5. **lecture brute** — texte exact, cellule vide = absente, aucun index implicite ; une ligne plus longue
   (champs non vides en trop) ou plus courte que l'en-tête est **refusée** avec ses numéros de ligne :
   aucune colonne n'est jamais décalée ; seuls des champs finaux vides en trop sont tolérés (et comptés) ;
6. **profilage** — `profiler.TableProfiler` sur chaque lot (nombres, dates, marqueurs d'absence) ;
7. **diagnostics** — rassemblés dans le `SourceProfile`, sérialisable et versionné.

Le profil enregistre l'empreinte SHA-256 de la source : l'import relit le fichier **avec le profil validé
à l'aperçu** (`read_with_profile`) et refuse si le fichier a changé. Le profil est conservé côté serveur ;
le client ne renvoie que ses réponses aux questions, contrôlées contre le profil (`resolve_confirmations`).

Les limites du module 02 (lignes, colonnes, cellules, longueur de cellule) sont appliquées à chaque
enregistrement par `assemble._count_cells`, avant toute accumulation en mémoire.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.exact import factorize as exact_factorize
from src.ingestion import encoding as encoding_mod
from src.ingestion.diagnostics import ERROR, INFO, WARNING, Collector, Diagnostic, ReadError
from src.ingestion.profiler import TableProfiler

PROFILE_VERSION = "1.1"           # 1.1 (M03-L03) : indices de contenu `traits`, ordre des dates par succession
READABLE_PROFILE_VERSIONS = ("1.0", "1.1")   # 1.0 se relit : changement additif
READER_VERSION = "1.1.0"
DELIMITERS = (";", ",", "\t", "|")
DELIMITER_LABELS = {";": "point-virgule", ",": "virgule", "\t": "tabulation", "|": "barre verticale"}
SNIFF_CHARS = 256 * 1024
SNIFF_RECORDS = 200
MAX_PREAMBLE = 20
DEFAULT_BATCH_ROWS = 50_000
HASH_CHUNK = 1 << 20
FLAG_ENV = "HORIZON_INGESTION_READER"


def enabled() -> bool:
    """Indicateur de retour arrière (`legacy` = anciens chemins de lecture), retiré au lot L10."""
    value = os.environ.get(FLAG_ENV, "v1").strip().lower()
    if value not in ("v1", "legacy"):
        raise RuntimeError(f"{FLAG_ENV} doit valoir « v1 » ou « legacy »")
    return value == "v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Profil
# ---------------------------------------------------------------------------
@dataclass
class SourceProfile:
    format: str
    source: Dict[str, Any]
    encoding: Dict[str, Any] = field(default_factory=dict)
    dialect: Dict[str, Any] = field(default_factory=dict)
    header: Dict[str, Any] = field(default_factory=dict)
    columns: List[Dict[str, Any]] = field(default_factory=list)
    rows: int = 0
    records: int = 0
    sheets: List[Dict[str, Any]] = field(default_factory=list)
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    ambiguities: List[Dict[str, Any]] = field(default_factory=list)
    confirmations: Dict[str, str] = field(default_factory=dict)
    profile_version: str = PROFILE_VERSION
    reader_version: str = READER_VERSION

    @property
    def column_names(self) -> List[str]:
        return [c["name"] for c in self.columns]

    def to_dict(self) -> Dict[str, Any]:
        return {"profile_version": self.profile_version, "reader_version": self.reader_version,
                "format": self.format, "source": dict(self.source), "encoding": dict(self.encoding),
                "dialect": dict(self.dialect), "header": dict(self.header), "columns": list(self.columns),
                "rows": self.rows, "records": self.records, "sheets": list(self.sheets),
                "anomalies": list(self.anomalies), "ambiguities": list(self.ambiguities),
                "confirmations": dict(self.confirmations)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceProfile":
        if not isinstance(data, dict) or data.get("profile_version") not in READABLE_PROFILE_VERSIONS:
            raise ValueError("Version de profil de lecture non prise en charge.")
        fields = ("format", "source", "encoding", "dialect", "header", "columns", "rows", "records", "sheets",
                  "anomalies", "ambiguities", "confirmations", "profile_version", "reader_version")
        return cls(**{k: data[k] for k in fields if k in data})

    def save(self, path: Path) -> None:
        tmp = Path(path).with_name(Path(path).name + ".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "SourceProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> Dict[str, Any]:
        """Vue montrée à l'utilisateur (aperçu) : lecture retenue, constats, questions."""
        return {"format": self.format, "encoding": self.encoding.get("label"), "bom": self.encoding.get("bom"),
                "delimiter": self.dialect.get("label"), "line_terminator": self.dialect.get("line_terminator"),
                "header_line": self.header.get("line"), "skipped_before_header": self.header.get("skipped", 0),
                "rows": self.rows, "anomalies": [a for a in self.anomalies if a.get("severity") != INFO] +
                [a for a in self.anomalies if a.get("severity") == INFO],
                "ambiguities": self.ambiguities, "reader_version": self.reader_version}


# ---------------------------------------------------------------------------
# Dialecte et en-têtes
# ---------------------------------------------------------------------------
@dataclass
class Dialect:
    delimiter: str
    width: int
    header_index: int                  # rang de l'enregistrement d'en-tête (0 = premier enregistrement)
    line_terminator: str
    alternatives: List[str] = field(default_factory=list)


def _blank(record: List[str]) -> bool:
    return not any(f.strip() for f in record)


def _line_terminator(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    kinds = [name for name, n in (("CRLF", crlf), ("LF", lf), ("CR", cr)) if n]
    return kinds[0] if len(kinds) == 1 else ("mixte" if kinds else "aucune")


def _candidate(text: str, truncated: bool, delimiter: str) -> Optional[Tuple[float, int, int]]:
    try:
        records = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"',
                                  doublequote=True, strict=False))
    except csv.Error:
        return None
    if truncated and len(records) > 1:
        records = records[:-1]
    records = records[:SNIFF_RECORDS]
    useful = [(i, r) for i, r in enumerate(records) if not _blank(r)]
    if not useful:
        return None
    body = useful[1:] or useful
    counts = Counter(len(r) for _, r in body)
    top = max(counts.values())
    tied = [w for w, n in counts.items() if n == top]
    first = len(useful[0][1])
    width = first if first in tied else max(tied)
    header = None
    for i, r in useful[:MAX_PREAMBLE + 1]:
        filled = sum(1 for f in r if f.strip())
        if len(r) == width and filled >= max(1, width / 2):
            header = i
            break
    if header is None:
        header = useful[0][0]
    after = [r for i, r in useful if i >= header]
    score = sum(1 for r in after if len(r) == width) / len(after)
    return score, width, header


def sniff(text: str, truncated: bool) -> Dialect:
    scored = []
    for order, delimiter in enumerate(DELIMITERS):
        found = _candidate(text, truncated, delimiter)
        if found and found[1] >= 2:
            scored.append((found[0], found[1], -order, delimiter, found[2]))
    terminator = _line_terminator(text)
    if not scored:
        found = _candidate(text, truncated, ",")
        return Dialect(",", 1, found[2] if found else 0, terminator)
    scored.sort(reverse=True)
    best = scored[0]
    alternatives = [s[3] for s in scored[1:] if s[0] == best[0]]
    return Dialect(best[3], best[1], best[4], terminator, alternatives)


def header_names(raw: List[str], collector: Collector, line: int) -> Tuple[List[str], List[str]]:
    """Noms de colonnes : vides → `colonne_N`, doublons → `_2`, `_3`… ; chaque cas est un diagnostic."""
    original = [str(h) if h is not None else "" for h in raw]
    names: List[str] = []
    seen: Dict[str, int] = {}
    for j, name in enumerate(original):
        shown = name.strip() if isinstance(name, str) else str(name)
        if not shown:
            shown = f"colonne_{j + 1}"
            collector.add("header.empty", WARNING, "En-tête vide : la colonne a reçu un nom provisoire.",
                          line=line, column=shown)
        names.append(shown)
    out: List[str] = []
    for name in names:
        n = seen.get(name, 0)
        if n:
            renamed = f"{name}_{n + 1}"
            collector.add("header.duplicate", WARNING,
                          f"En-tête « {name} » présent plusieurs fois : la colonne suivante est nommée « {renamed} ».",
                          line=line, column=renamed, details={"original": name})
            out.append(renamed)
        else:
            out.append(name)
        seen[name] = n + 1
    return out, original


# ---------------------------------------------------------------------------
# Lecture CSV
# ---------------------------------------------------------------------------
def _count_cells() -> Callable[[List[Any], Dict[str, int], int], None]:
    from src.workspace import assemble as asm      # import tardif : assemble importe ce module
    return asm._count_cells


def _limit_error(message: str) -> Exception:
    from src.workspace import assemble as asm
    return asm.ImportLimitError(message)


def _open_text(path: Path, enc: encoding_mod.EncodingResult) -> io.TextIOWrapper:
    raw = Path(path).open("rb")
    raw.seek(enc.bom_length)
    return io.TextIOWrapper(raw, encoding=enc.encoding, errors="strict", newline="")


def _detect_dialect(path: Path, enc: encoding_mod.EncodingResult) -> Dialect:
    with _open_text(path, enc) as handle:
        text = handle.read(SNIFF_CHARS)
        truncated = bool(handle.read(1))
    return sniff(text, truncated)


@dataclass
class _Layout:
    delimiter: str
    header_index: int
    names: List[str]
    width: int


def _without_nul(handle: Iterator[str]) -> Iterator[str]:
    """Lignes physiques du fichier ; un caractère NUL est refusé (M03-L08). Python < 3.11 le refusait dans
    `csv.reader` (« line contains NUL ») ; depuis 3.11 il est accepté, et pandas confond ensuite « M1\\x00 » avec
    « M1 » (tables de hachage de chaînes C) : une série pouvait disparaître sans être signalée."""
    for number, line in enumerate(handle, start=1):
        if "\x00" in line:
            raise ReadError(Diagnostic(
                "csv.nul_character", ERROR, f"Le fichier contient un caractère nul (octet 0) ligne {number} : ce "
                "n'est pas un texte valide pour un identifiant ou une valeur.", line=number,
                action="Réenregistrez le fichier en CSV UTF-8 depuis votre tableur, puis déposez-le à nouveau."))
        yield line


def _records(path: Path, enc: encoding_mod.EncodingResult, delimiter: str,
             budget: Dict[str, int]) -> Iterator[Tuple[int, int, List[str]]]:
    """(ligne de début, ligne de fin, champs) de chaque enregistrement ; limites M02 appliquées."""
    count_cells = _count_cells()
    from src.workspace import assemble as asm
    csv.field_size_limit(asm.MAX_CELL_TEXT_CHARS)
    with _open_text(path, enc) as handle:
        reader = csv.reader(_without_nul(handle), delimiter=delimiter, quotechar='"', doublequote=True,
                            strict=True)
        previous = 0
        index = 0
        while True:
            try:
                record = next(reader)
            except StopIteration:
                return
            except csv.Error as exc:
                line = reader.line_num or previous + 1
                if "field larger than field limit" in str(exc):
                    raise _limit_error(f"Ligne {line} : une cellule dépasse {asm.MAX_CELL_TEXT_CHARS} caractères.") \
                        from exc
                raise ReadError(Diagnostic(
                    "csv.malformed", ERROR, f"Le fichier CSV est mal formé vers la ligne {line} "
                    "(guillemet non fermé, caractère nul ou guillemet mal placé).", line=line,
                    cause=str(exc), action="Vérifiez les guillemets de cette ligne ou réenregistrez le fichier en CSV."
                )) from exc
            except UnicodeDecodeError as exc:   # fichier modifié entre la détection et la lecture
                raise ReadError(Diagnostic("encoding.changed", ERROR,
                                           "Le fichier a changé pendant sa lecture.", cause=str(exc),
                                           action="Déposez-le à nouveau.")) from exc
            index += 1
            count_cells(record, budget, index)
            yield previous + 1, reader.line_num, record
            previous = reader.line_num


def _data_batches(path: Path, enc: encoding_mod.EncodingResult, layout: _Layout, budget: Dict[str, int],
                  batch_rows: int, collector: Collector, strict_shape: bool,
                  on_header: Optional[Callable[[List[str], int], None]] = None) -> Iterator[pd.DataFrame]:
    rows: List[List[Any]] = []
    produced = 0
    nan = np.nan
    ragged: List[int] = []
    ragged_count = 0
    width = layout.width
    for idx, (start, end, record) in enumerate(_records(path, enc, layout.delimiter, budget)):
        if idx < layout.header_index:
            if _blank(record):
                collector.add("header.blank_before", INFO, "Ligne(s) vide(s) avant les en-têtes ignorée(s).",
                              line=start)
            else:
                collector.add("header.preamble", INFO, "Ligne(s) de titre avant les en-têtes ignorée(s).",
                              line=start)
            continue
        if idx == layout.header_index:
            if on_header:
                on_header(record, start)
            continue
        if not record or (len(record) < width and _blank(record)):
            collector.add("row.blank", INFO, "Ligne(s) vide(s) ignorée(s) dans les données.", line=start)
            continue
        if len(record) != width:
            extra = record[width:]
            if len(record) > width and not any(f.strip() for f in extra):
                collector.add("row.trailing_empty_fields", INFO,
                              "Séparateurs vides en fin de ligne ignorés (aucune valeur perdue).", line=start)
                record = record[:width]
            else:
                ragged_count += 1
                if len(ragged) < 5:
                    ragged.append(start)
                if strict_shape:
                    break
                continue
        rows.append([v if v != "" else nan for v in record])
        if len(rows) >= batch_rows:
            frame = pd.DataFrame(rows, columns=layout.names, dtype=object)
            frame.index = pd.RangeIndex(produced, produced + len(rows))
            produced += len(rows)
            rows = []
            yield frame
    if ragged_count:
        raise ReadError(Diagnostic(
            "row.width", ERROR,
            f"{ragged_count if not strict_shape else 'Au moins une'} ligne(s) n'ont pas le même nombre de colonnes "
            f"que les en-têtes ({width}) : ligne(s) {', '.join(map(str, ragged))}"
            f"{'…' if ragged_count > len(ragged) else ''}. Aucune colonne n'est décalée : le fichier est refusé.",
            line=ragged[0], count=ragged_count, lines=ragged,
            action="Corrigez ces lignes (séparateur ou guillemets en trop ou manquants) puis déposez le fichier."))
    frame = pd.DataFrame(rows, columns=layout.names, dtype=object)
    frame.index = pd.RangeIndex(produced, produced + len(rows))
    if len(rows) or produced == 0:
        yield frame


MAX_SHARED_VALUES = 200_000


class ColumnBuilder:
    """Assemble des lots lus en colonnes (M03-L08, ING-16).

    Chaque lot est versé colonne par colonne dans des tableaux d'objets, puis les colonnes sont réunies une
    seule fois : ni liste de DataFrames, ni concaténation finale de tables. Les valeurs textuelles répétées
    (dates, magasins, produits, petites quantités) sont PARTAGÉES : la même chaîne n'est conservée qu'une fois
    par colonne (égalité exacte de Python, aucune conversion : « 007 » et « 7 » restent distincts). Le partage
    s'arrête pour une colonne au-delà de `MAX_SHARED_VALUES` valeurs distinctes (mémoire du dictionnaire
    bornée) ; les valeurs suivantes sont gardées telles quelles. Résultat identique, valeur par valeur, à la
    concaténation des lots."""

    def __init__(self, names: List[str]):
        self.names = list(names)
        self.parts: List[List[np.ndarray]] = [[] for _ in self.names]
        self.pools: List[Optional[Dict[str, str]]] = [{} for _ in self.names]
        self.rows = 0

    def add(self, frame: pd.DataFrame) -> None:
        if list(frame.columns) != self.names:
            raise ValueError("Lot dont les colonnes diffèrent du tableau en cours.")
        for j in range(len(self.names)):
            values = frame.iloc[:, j].to_numpy(dtype=object)
            pool = self.pools[j]
            if pool is not None and len(values):
                codes, uniques = exact_factorize(values, use_na_sentinel=False)
                shared = np.empty(len(uniques), dtype=object)
                for k, value in enumerate(uniques):
                    shared[k] = pool.setdefault(value, value) if isinstance(value, str) else value
                values = shared[codes]
                if len(pool) > MAX_SHARED_VALUES:
                    self.pools[j] = None
            self.parts[j].append(values)
        self.rows += len(frame)

    def frame(self) -> pd.DataFrame:
        data = {}
        for j, name in enumerate(self.names):
            parts, self.parts[j] = self.parts[j], []
            data[name] = np.concatenate(parts) if parts else np.array([], dtype=object)
        self.pools = [None for _ in self.names]
        return pd.DataFrame(data, columns=self.names, dtype=object, index=pd.RangeIndex(self.rows))


def _empty_file(path: Path, enc: Optional[encoding_mod.EncodingResult]) -> ReadError:
    return ReadError(Diagnostic("file.empty", ERROR, "Le fichier est vide : aucune ligne d'en-têtes ni de données.",
                                action="Vérifiez l'export puis déposez le bon fichier."))


def _base_profile(path: Path, name: Optional[str], enc: encoding_mod.EncodingResult, dialect: Dialect,
                  sha256: str) -> SourceProfile:
    return SourceProfile(
        format="csv",
        source={"sha256": sha256, "size": Path(path).stat().st_size, "name": name or Path(path).name},
        encoding={"name": enc.encoding, "label": enc.label, "bom": enc.bom, "attempts": enc.attempts},
        dialect={"delimiter": dialect.delimiter, "label": DELIMITER_LABELS.get(dialect.delimiter, dialect.delimiter),
                 "quotechar": '"', "doublequote": True, "line_terminator": dialect.line_terminator,
                 "alternatives": dialect.alternatives})


def scan_csv(path: Path, *, name: Optional[str] = None, budget: Optional[Dict[str, int]] = None,
             batch_rows: int = DEFAULT_BATCH_ROWS, collect: bool = True,
             preview_rows: int = 0) -> Tuple[SourceProfile, Optional[pd.DataFrame]]:
    """Lit et profile un CSV en une passe (après la vérification d'encodage). Rend le profil et, si
    `collect`, le tableau entier (texte brut) ; sinon les `preview_rows` premières lignes."""
    path = Path(path)
    budget = budget if budget is not None else {"rows": 0, "cells": 0}
    records_before = budget.get("rows", 0)
    if path.stat().st_size == 0:
        raise _empty_file(path, None)
    sha256 = file_sha256(path)
    enc = encoding_mod.detect(path)
    dialect = _detect_dialect(path, enc)
    collector = Collector()
    profile = _base_profile(path, name, enc, dialect, sha256)
    for d in enc.diagnostics:
        profile.anomalies.append(d.to_dict())
    if dialect.alternatives:
        collector.add("dialect.ambiguous", WARNING,
                      f"Séparateur retenu : {DELIMITER_LABELS[dialect.delimiter]} ; "
                      f"{', '.join(DELIMITER_LABELS[a] for a in dialect.alternatives)} donnerait une lecture aussi "
                      "régulière.")
    if dialect.line_terminator == "mixte":
        collector.add("dialect.mixed_line_endings", INFO, "Fins de ligne mélangées (LF et CRLF) : toutes lues.")

    state: Dict[str, Any] = {}

    def on_header(record: List[str], line: int) -> None:
        names, original = header_names(record, collector, line)
        state.update(names=names, original=original, line=line)

    # passe 1 bis : en-têtes (le rang est connu ; l'enregistrement est relu pour ses noms exacts)
    layout = _Layout(dialect.delimiter, dialect.header_index, [], dialect.width)
    header_seen = False
    for idx, (start, _end, record) in enumerate(_records(path, enc, dialect.delimiter, {"rows": 0, "cells": 0})):
        if idx == dialect.header_index:
            if _blank(record):
                break
            names, _original = header_names(record, Collector(), start)
            layout.names, layout.width = names, len(names)
            header_seen = True
            break
    if not header_seen:
        raise _empty_file(path, enc)

    profiler = TableProfiler(layout.names)
    frames: List[pd.DataFrame] = []
    builder = ColumnBuilder(layout.names) if collect else None
    kept = 0
    for frame in _data_batches(path, enc, layout, budget, batch_rows, collector, strict_shape=False,
                               on_header=on_header):
        profiler.update(frame)
        if builder is not None:
            builder.add(frame)
        elif kept < preview_rows:
            frames.append(frame.iloc[:preview_rows - kept])
            kept += len(frames[-1])
    result = profiler.finish()
    profile.header = {"index": dialect.header_index, "line": state.get("line"),
                      "skipped": dialect.header_index, "names": state.get("names", layout.names),
                      "original": state.get("original", layout.names)}
    profile.columns = result["columns"]
    profile.rows = result["rows"]
    profile.records = budget.get("rows", 0) - records_before
    profile.ambiguities = result["ambiguities"]
    profile.anomalies += [d.to_dict() for d in collector.items()] + [d.to_dict() for d in result["diagnostics"]]
    if builder is not None:
        return profile, builder.frame()
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else (frames[0] if frames else
                                                                            pd.DataFrame(columns=layout.names))
    frame.index = pd.RangeIndex(len(frame))
    return profile, frame


def iter_batches(path: Path, profile: SourceProfile, *, batch_rows: int = DEFAULT_BATCH_ROWS,
                 budget: Optional[Dict[str, int]] = None, verify: bool = True) -> Iterator[pd.DataFrame]:
    """Relit un CSV avec un profil validé, par lots de `batch_rows` lignes (index continus).

    Aucune redétection : encodage, séparateur et rang d'en-tête viennent du profil. Le fichier doit avoir
    la même empreinte que lors du profilage ; les en-têtes relus doivent être identiques."""
    if profile.format != "csv":
        raise ValueError("iter_batches ne lit que des sources CSV.")
    if batch_rows < 1:
        raise ValueError("batch_rows doit être au moins 1.")
    path = Path(path)
    if verify:
        check_unchanged(path, profile)
    enc = encoding_mod.EncodingResult(profile.encoding["name"], profile.encoding.get("bom"),
                                      _bom_length(profile.encoding), [])
    layout = _Layout(profile.dialect["delimiter"], int(profile.header["index"]), profile.column_names,
                     len(profile.columns))
    seen: Dict[str, Any] = {}

    def on_header(record: List[str], line: int) -> None:
        names, _ = header_names(record, Collector(), line)
        if names != layout.names:
            raise ReadError(Diagnostic("profile.header_changed", ERROR,
                                       "Les en-têtes relus ne correspondent pas au profil de l'aperçu.",
                                       action="Déposez le fichier à nouveau."))
        seen["header"] = True

    yield from _data_batches(path, enc, layout, budget if budget is not None else {"rows": 0, "cells": 0},
                             batch_rows, Collector(), strict_shape=True, on_header=on_header)


def _bom_length(info: Dict[str, Any]) -> int:
    bom = info.get("bom")
    if not bom:
        return 0
    for raw, _encoding, label in encoding_mod.BOMS:
        if label == bom:
            return len(raw)
    raise ValueError("BOM inconnu dans le profil.")


def check_unchanged(path: Path, profile: SourceProfile) -> None:
    source = profile.source
    stat = Path(path).stat()
    if stat.st_size != source.get("size") or file_sha256(path) != source.get("sha256"):
        raise ReadError(Diagnostic(
            "profile.source_changed", ERROR,
            "Le fichier a changé depuis son aperçu : le profil de lecture n'est plus valable.",
            action="Déposez le fichier à nouveau pour relancer l'aperçu."))


def read_with_profile(path: Path, profile: SourceProfile, *, budget: Optional[Dict[str, int]] = None,
                      batch_rows: int = DEFAULT_BATCH_ROWS) -> pd.DataFrame:
    """Lecture complète reproduite à partir d'un profil validé ; refus si le résultat diffère du profil.

    M03-L08 : les lots sont versés au fur et à mesure dans un `ColumnBuilder` (pas de liste de lots ni de
    concaténation) ; un fichier qui s'allonge depuis l'aperçu est refusé dès le lot fautif."""
    builder = ColumnBuilder(profile.column_names)

    def changed(rows: int) -> ReadError:
        return ReadError(Diagnostic("profile.rows_changed", ERROR,
                                    f"Relecture : {rows} lignes au lieu des {profile.rows} de l'aperçu.",
                                    action="Déposez le fichier à nouveau."))
    for frame in iter_batches(path, profile, batch_rows=batch_rows, budget=budget):
        builder.add(frame)
        if builder.rows > profile.rows:
            raise changed(builder.rows)
    if builder.rows != profile.rows:
        raise changed(builder.rows)
    return builder.frame()


# ---------------------------------------------------------------------------
# Confirmations (réponses de l'utilisateur, contrôlées contre le profil serveur)
# ---------------------------------------------------------------------------
NUMERIC_FIELDS = ("quantity", "price", "stock")


def resolve_confirmations(profile: SourceProfile, mapping: Dict[str, Optional[str]],
                          answers: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, str], List[Dict[str, Any]]]:
    """→ (conventions numériques {colonne: point|comma}, ordres de dates {colonne: day_first|month_first},
    questions restées sans réponse pour les colonnes utilisées). Une réponse inconnue est refusée."""
    by_id = {a["id"]: a for a in profile.ambiguities}
    for key, value in (answers or {}).items():
        item = by_id.get(key)
        if item is None or value not in {o["value"] for o in item["options"]}:
            raise ReadError(Diagnostic("profile.bad_confirmation", ERROR,
                                       "Réponse inattendue à une question de lecture.",
                                       action="Relancez l'aperçu du fichier."))
    used_numbers = {mapping.get(f) for f in NUMERIC_FIELDS if mapping.get(f)}
    used_dates = {mapping.get("date")} if mapping.get("date") else set()
    numbers: Dict[str, str] = {}
    orders: Dict[str, str] = {}
    pending: List[Dict[str, Any]] = []
    for item in profile.ambiguities:
        column = item["column"]
        relevant = column in (used_numbers if item["kind"] == "number" else used_dates)
        answer = (answers or {}).get(item["id"])
        if answer:
            (numbers if item["kind"] == "number" else orders)[column] = answer
        elif relevant:
            pending.append(item)
    return numbers, orders, pending


def profile_path(upload: Path) -> Path:
    """Profil serveur d'un dépôt en attente : « <id>.profile.json » (jamais « <id>__… », réservé aux fichiers)."""
    upload = Path(upload)
    return upload.with_name(upload.name.split("__", 1)[0] + ".profile.json")
