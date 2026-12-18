"""Assemblage de plusieurs fichiers d'une entreprise en un historique de ventes quotidien.

Une entreprise exporte rarement « un » fichier : ventes par mois ou par magasin, stock à part,
catalogue articles, grille de prix, calendrier des promotions, le tout parfois dans un ZIP ou un
classeur Excel à plusieurs onglets. Ce module en fait la table que `ingest.normalize` attend
(date, magasin, produit, quantité, prix, promo, stock), sans rien décider en silence : chaque
choix est consigné en français courant et peut être corrigé par l'utilisateur.

Méthode (modèle en étoile : une table de faits, les ventes, et des tables qui s'y rattachent) :

1. **Lecture** : CSV (séparateur et encodage détectés), Excel (chaque onglet, lignes de titre
   ignorées), ZIP (un niveau d'imbrication, protections contre les archives piégées). Un tableau
   « une colonne par date » est remis à plat.
2. **Reconnaissance des colonnes** : nom (synonymes FR/EN/ES, exact puis partiel) *et* contenu
   (part de dates lisibles, de nombres, de valeurs oui/non, cardinalité).
3. **Rôle de chaque tableau** : ventes (date + produit + quantité), stock, prix, promotions
   (dates ou périodes), catalogue produits / magasins (sans date, une ligne par clé), ou ignoré.
   Le nom du fichier départage les cas ambigus (« stock_semaine.xlsx »).
4. **Ventes réunies** : les fichiers de ventes sont empilés. Si deux fichiers couvrent le même
   jour, magasin et produit (exports qui se recouvrent), une seule source est gardée pour cette
   clé : celle qui va le plus loin dans le temps (export le plus récent), sans double comptage.
   Des fichiers sans colonne magasin qui se recouvrent avec des valeurs différentes sont
   probablement « un fichier par magasin » : la question est posée à l'utilisateur.
5. **Rattachements** :
   - stock : jointure exacte date + (magasin) + produit, dernière valeur du jour ;
   - prix : jointure « au plus récent » (dernier prix connu à la date de vente, par produit et
     magasin), sans écraser un prix présent dans les ventes ;
   - promotions : périodes début / fin développées en jours, ou jours marqués ;
   - catalogue / magasins : la colonne clé est trouvée par inclusion des valeurs (part des
     produits vendus présents dans la colonne, valeurs uniques), comme pour la découverte de
     clés étrangères ; le libellé remplace le code s'il est sans ambiguïté, le prix catalogue
     complète un prix absent.
6. **Rapport** : rôle et colonnes retenues pour chaque fichier, taux de rattachement, doublons
   écartés, questions éventuelles.

Rien n'est écrit ici : `assemble` renvoie la table et le rapport ; les fichiers d'origine sont
conservés tels quels par l'appelant.
"""
from __future__ import annotations

import csv
import io
import os
import re
import stat
import tempfile
import unicodedata
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.ingestion import encoding as ingestion_encoding
from src.ingestion import mapping as ingestion_mapping
from src.ingestion import numbers as ingestion_numbers
from src.ingestion import reader as ingestion_reader
from src.workspace import colmatch
from src.workspace import clean
from src.workspace.ingest import TRUE_WORDS, FALSE_WORDS, _to_number

ROLES = {"sales": "Ventes", "stock": "Stock", "prices": "Prix", "promotions": "Promotions",
         "catalog": "Catalogue produits", "stores": "Magasins", "other": "Non utilisé"}
TABLE_EXT = (".csv", ".txt", ".tsv", ".xlsx", ".xlsm")
def _archive_limit(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not 1 <= value <= maximum:
        raise RuntimeError(f"{name} must be between 1 and {maximum}")
    return value


MAX_UNZIPPED = _archive_limit("HORIZON_MAX_UNZIPPED_ARCHIVE_BYTES", 512 * 1024 ** 2, 4 * 1024 ** 3)
MAX_TEMP_BYTES = _archive_limit("HORIZON_MAX_IMPORT_TEMP_BYTES", 768 * 1024 ** 2, 4 * 1024 ** 3)
MAX_RATIO = 200
MAX_ARCHIVE_ENTRIES = _archive_limit("HORIZON_MAX_ARCHIVE_ENTRIES", 10_000, 100_000)
MAX_EXCEL_SHEETS = 64
MAX_IMPORT_ROWS = 1_000_000
MAX_IMPORT_COLUMNS = 200
MAX_IMPORT_CELLS = 5_000_000
MAX_CELL_TEXT_CHARS = 16_384

# concept → synonymes normalisés (minuscules, sans accents ni ponctuation)
CONCEPTS: Dict[str, List[str]] = {
    "date": ["date", "jour", "day", "ds", "fecha", "datevente", "dateticket", "datejour", "orderdate",
             "salesdate", "datedevente", "dateoperation", "datemouvement", "dateinventaire",
             "invoicedate", "transactiondate", "datefacture"],
    "start": ["datedebut", "debut", "start", "startdate", "du", "from", "validfrom", "datedeb", "fechainicio"],
    "end": ["datefin", "fin", "end", "enddate", "au", "to", "validto", "jusquau", "fechafin"],
    "quantity": ["quantity", "quantite", "qty", "qte", "units", "unitsales", "sales", "ventes", "volume",
                 "qtevendue", "quantitevendue", "nbvendus", "unitesvendues", "vendu", "sold", "qtysold",
                 "cantidad", "unidades"],
    "stock": ["stock", "inventaire", "inventory", "onhand", "qtestock", "quantitestock", "enstock",
              "disponible", "stockfinal", "stockfin", "niveaustock", "stocklevel", "existencias"],
    "price": ["price", "prix", "unitprice", "prixunitaire", "sellprice", "prixvente", "pv", "pvttc", "prixttc",
              "prixht", "tarif", "precio"],
    "promo": ["onpromo", "promo", "promotion", "onpromotion", "ispromo", "enpromo", "enpromotion", "remise",
              "discount", "offre", "operation"],
    "store_id": ["storeid", "store", "storenbr", "magasin", "shop", "boutique", "site", "pointdevente",
                 "codemagasin", "idmagasin", "etablissement", "agence", "tienda", "sucursal"],
    "product_id": ["productid", "product", "produit", "article", "item", "itemid", "itemnbr", "sku", "ean",
                   "family", "famille", "codearticle", "reference", "ref", "refarticle", "codeproduit",
                   "idproduit", "itemcode", "gencod", "producto", "codigo", "stockcode", "productcode", "codeean",
                   "barcode", "upc"],
    "product_label": ["libelle", "designation", "nomproduit", "productname", "libellearticle", "label",
                      "description", "nomarticle", "itemname", "nom", "name"],
    "store_label": ["nommagasin", "libellemagasin", "storename", "enseigne", "nom", "name"],
}
FILE_HINTS = {
    "sales": ["vente", "sales", "ticket", "transaction", "ca", "chiffre", "caisse", "venta"],
    "stock": ["stock", "inventaire", "inventory", "existencia"],
    "prices": ["prix", "price", "tarif", "precio"],
    "promotions": ["promo", "operation", "remise", "offre"],
    "catalog": ["article", "produit", "catalogue", "product", "item", "referentiel", "nomenclature"],
    "stores": ["magasin", "store", "boutique", "site", "tienda", "etablissement"],
    "calendar": ["holiday", "ferie", "calendrier", "event", "evenement"],
}


def _norm(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _tokens(name: str) -> List[str]:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return [t for t in re.split(r"[^a-z]+", s) if t]


# ---------------------------------------------------------------------------
# 1. Lecture
# ---------------------------------------------------------------------------
class NoSalesError(ValueError):
    """Aucun fichier de ventes : `report` décrit ce qui a été trouvé, pour que l'utilisateur corrige."""

    def __init__(self, message: str, report: Dict[str, Any]):
        super().__init__(message)
        self.report = report


class ImportLimitError(ValueError):
    """The whole deposit exceeds an enforced parsing or resource boundary."""


@dataclass
class Table:
    id: str
    name: str                    # « ventes_2024.csv » ou « stock.xlsx › Semaine »
    df: pd.DataFrame
    notes: List[str] = field(default_factory=list)
    reading: Optional[Dict[str, Any]] = None     # résumé du profil de lecture (M03-L02)


def _decode(raw: bytes) -> Tuple[str, str]:
    """Texte d'un échantillon : règles strictes du lecteur (BOM, UTF-8 strict, repli cp1252 contrôlé)."""
    if ingestion_reader.enabled():
        return ingestion_encoding.decode_bytes(raw)
    return _legacy_decode(raw)


def _legacy_decode(raw: bytes) -> Tuple[str, str]:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


def _csv_separator(sample: str) -> str:
    """Séparateur décidé sur plusieurs enregistrements (lecteur M03-L02), plus sur la seule 1re ligne."""
    if ingestion_reader.enabled():
        return ingestion_reader.sniff(sample, truncated=True).delimiter
    try:
        return csv.Sniffer().sniff(sample.split("\n", 1)[0] + "\n", delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _count_cells(values: Iterable[Any], budget: Dict[str, int], row_number: int) -> None:
    width = len(values)
    if width > MAX_IMPORT_COLUMNS:
        raise ImportLimitError(
            f"Votre fichier dépasse la limite autorisée de {_format_count(MAX_IMPORT_COLUMNS)} colonnes "
            f"({_format_count(width)} détectées). Réduisez le nombre de colonnes avant de réessayer; "
            "les données précédentes ne sont pas modifiées."
        )
    budget["rows"] += 1
    budget["cells"] += sum(value is not None and value != "" for value in values)
    if budget["rows"] > MAX_IMPORT_ROWS:
        raise ImportLimitError(
            f"Votre fichier dépasse la limite autorisée de {_format_count(MAX_IMPORT_ROWS)} lignes "
            f"(au moins {_format_count(budget['rows'])} détectées). Réduisez le volume des données avant "
            "de réessayer; les données précédentes ne sont pas modifiées."
        )
    if budget["cells"] > MAX_IMPORT_CELLS:
        raise ImportLimitError(
            f"Votre fichier dépasse la limite autorisée de {_format_count(MAX_IMPORT_CELLS)} cellules "
            f"renseignées (au moins {_format_count(budget['cells'])} détectées). Réduisez le volume des "
            "données avant de réessayer; les données précédentes ne sont pas modifiées."
        )
    for value in values:
        if isinstance(value, str) and len(value) > MAX_CELL_TEXT_CHARS:
            raise ImportLimitError(
                f"Une cellule dépasse la limite autorisée de {_format_count(MAX_CELL_TEXT_CHARS)} caractères "
                f"({_format_count(len(value))} détectés, ligne {_format_count(row_number)}). Réduisez le "
                "contenu de cette cellule avant de réessayer; les données précédentes ne sont pas modifiées."
            )


def read_csv_path(path: Path, budget: Dict[str, int]) -> Tuple[pd.DataFrame, str]:
    """Tableau brut (texte exact) d'un CSV et nom d'encodage historique (« utf-8-sig », « cp1252 »…)."""
    if ingestion_reader.enabled():
        frame, profile = read_csv_profiled(path, budget)
        return frame, ("utf-8-sig" if profile.encoding["name"] == "utf-8" else profile.encoding["name"])
    return _legacy_read_csv_path(path, budget)


def read_csv_profiled(path: Path, budget: Dict[str, int], name: Optional[str] = None
                      ) -> Tuple[pd.DataFrame, "ingestion_reader.SourceProfile"]:
    profile, frame = ingestion_reader.scan_csv(path, name=name, budget=budget, collect=True)
    return frame, profile


def _legacy_read_csv_path(path: Path, budget: Dict[str, int]) -> Tuple[pd.DataFrame, str]:
    with path.open("rb") as handle:
        sample = handle.read(65536)
    sample = sample.rsplit(b"\n", 1)[0] or sample
    _text, enc = _decode(sample)
    separator = _csv_separator(sample.decode(enc, errors="replace"))
    csv.field_size_limit(MAX_CELL_TEXT_CHARS)
    try:
        with path.open("r", encoding=enc, errors="replace", newline="") as handle:
            for row_number, values in enumerate(csv.reader(handle, delimiter=separator), start=1):
                _count_cells(values, budget, row_number)
    except csv.Error as exc:
        raise ImportLimitError("Le CSV contient une cellule invalide ou trop longue.") from exc
    frame = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False, na_values=[""],
                        encoding=enc, encoding_errors="replace")
    return frame, enc


def _header_row(block: pd.DataFrame) -> int:
    """Première ligne qui ressemble à des en-têtes (titres, dates d'édition au-dessus ignorés)."""
    for i in range(min(20, len(block))):
        row = block.iloc[i]
        filled = row.notna()
        if filled.sum() < 2 or filled.mean() < 0.5:
            continue
        vals = row[filled]
        if all(isinstance(v, str) and not _looks_number(v) for v in vals):
            return i
    return 0


def _looks_number(v: Any) -> bool:
    try:
        float(str(v).replace(",", ".").replace(" ", ""))
        return True
    except ValueError:
        return False


def read_excel_path(path: Path, budget: Dict[str, int], report: Optional[List[Dict[str, Any]]] = None
                    ) -> List[Tuple[str, pd.DataFrame, int]]:
    """Feuilles lisibles d'un classeur : valeurs en cache seulement (`data_only`), aucune formule ni macro
    exécutée, aucun lien externe suivi. `report` reçoit une fiche par feuille, retenue OU écartée (jamais de
    sélection silencieuse) : rang d'en-tête, dimensions, renommages d'en-têtes, zéros d'affichage."""
    from openpyxl import load_workbook
    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    out = []
    try:
        if len(workbook.worksheets) > MAX_EXCEL_SHEETS:
            raise ImportLimitError(f"Le classeur dépasse la limite de {MAX_EXCEL_SHEETS} feuilles.")
        for position, sheet in enumerate(workbook.worksheets):
            sheet.reset_dimensions()
            info: Dict[str, Any] = {"name": str(sheet.title), "index": position, "kept": False}
            if report is not None:
                report.append(info)
            display_zeros = _excel_display_zeros(sheet) if report is not None else {}
            values = []
            for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                _count_cells(row, budget, row_number)
                values.append(row)
            if not values:
                info["reason"] = "feuille vide"
                continue
            block = pd.DataFrame(values).dropna(how="all").dropna(axis=1, how="all")
            if block.shape[0] < 2 or block.shape[1] < 2:
                info["reason"] = "moins de deux lignes ou deux colonnes remplies"
                continue
            header = _header_row(block)
            collector = ingestion_reader.Collector()
            raw_names = [str(c).strip() if pd.notna(c) else "" for c in block.iloc[header]]
            names, _original = ingestion_reader.header_names(raw_names, collector, int(block.index[header]) + 1)
            df = block.iloc[header + 1:].copy()
            df.columns = names
            info.update(kept=True, header_row=int(block.index[header]) + 1, rows=len(df), columns=len(names),
                        anomalies=[d.to_dict() for d in collector.items()])
            zeros = {names[list(block.columns).index(j)]: n for j, n in display_zeros.items() if j in block.columns}
            if zeros:
                info["display_zeros"] = zeros
            out.append((str(sheet.title), df.reset_index(drop=True), header))
    finally:
        workbook.close()
    return out


def _excel_display_zeros(sheet, rows: int = 1000) -> Dict[int, int]:
    """Colonnes (rang 0) dont des cellules NUMÉRIQUES s'affichent avec des zéros initiaux (format « 00000 ») :
    la valeur stockée (42) diffère de l'affichage (00042). Constat seulement (rapprochement : lot L05)."""
    found: Dict[int, int] = {}
    for row in sheet.iter_rows(max_row=rows):
        for j, cell in enumerate(row):
            value = getattr(cell, "value", None)
            fmt = getattr(cell, "number_format", "") or ""
            if (isinstance(value, (int, float)) and not isinstance(value, bool) and re.fullmatch(r"0{2,}", fmt)
                    and float(value).is_integer() and len(str(int(value))) < len(fmt)):
                found[j] = found.get(j, 0) + 1
    return found


def _dedupe(cols: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    out = []
    for c in cols:
        n = seen.get(c, 0)
        out.append(c if n == 0 else f"{c}_{n + 1}")
        seen[c] = n + 1
    return out


def _skip(name: str) -> bool:
    base = name.replace("\\", "/").split("/")[-1]
    return (not base or base.startswith((".", "~$")) or "__MACOSX" in name or base.lower() == "thumbs.db")


Source = Union[bytes, Path, Callable[[], bytes]]


def _load(src: Source) -> bytes:
    if isinstance(src, bytes):
        return src
    if isinstance(src, Path):
        return src.read_bytes()
    return src()


def _account_archive_budget(budget: Dict[str, int], name: str, uncompressed: int, entries: int) -> None:
    budget["uncompressed"] += uncompressed
    budget["entries"] += entries
    if budget["uncompressed"] > MAX_UNZIPPED:
        raise ValueError(f"« {name} » dépasse la limite cumulée de {MAX_UNZIPPED} octets décompressés.")
    if budget["entries"] > MAX_ARCHIVE_ENTRIES:
        raise ValueError(f"« {name} » dépasse la limite cumulée de {MAX_ARCHIVE_ENTRIES} entrées d'archive.")


def _validated_archive_infos(name: str, zf: zipfile.ZipFile, *, check_ratio: bool):
    all_infos = zf.infolist()
    if len(all_infos) > MAX_ARCHIVE_ENTRIES:
        raise ValueError(f"« {name} » contient trop d'entrées (limite : {MAX_ARCHIVE_ENTRIES}).")
    infos = []
    for info in all_infos:
        normalized = info.filename.replace("\\", "/")
        parts = normalized.split("/")
        mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(mode)
        if (normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized)
                or any(part in (".", "..") for part in parts)):
            raise ValueError(f"« {name} » contient un chemin d'archive interdit.")
        if file_type not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 0x1:
            raise ValueError(f"« {name} » contient un lien, un fichier spécial ou une entrée chiffrée.")
        if not info.is_dir():
            infos.append(info)
    total = sum(info.file_size for info in infos)
    compressed = sum(info.compress_size for info in infos)
    if total > MAX_UNZIPPED:
        raise ValueError(f"« {name} » dépasse la limite de {MAX_UNZIPPED} octets décompressés.")
    if check_ratio and total > 50 * 1024 ** 2 and total / max(compressed, 1) > MAX_RATIO:
        raise ValueError(f"« {name} » est anormalement compressée (archive suspecte).")
    if check_ratio and any(
        info.file_size > 1024 ** 2 and info.file_size / max(info.compress_size, 1) > MAX_RATIO
        for info in infos
    ):
        raise ValueError(f"« {name} » contient un fichier anormalement compressé (archive suspecte).")
    return infos, total, len(all_infos)


def _validate_excel_archive(name: str, source: Source) -> Tuple[int, int]:
    archive_source = source if isinstance(source, Path) else io.BytesIO(_load(source))
    try:
        with zipfile.ZipFile(archive_source) as zf:
            infos, declared_total, entries = _validated_archive_infos(name, zf, check_ratio=False)
            actual_total = 0
            for info in infos:
                entry_bytes = 0
                with zf.open(info) as member:
                    while chunk := member.read(1024 * 1024):
                        entry_bytes += len(chunk)
                        actual_total += len(chunk)
                        if actual_total > MAX_UNZIPPED:
                            raise ValueError(f"« {name} » dépasse le plafond décompressé pendant la lecture.")
                if entry_bytes != info.file_size:
                    raise ValueError(f"« {name} » contient une entrée de taille incohérente.")
            if actual_total != declared_total:
                raise ValueError(f"« {name} » contient des tailles ZIP incohérentes.")
            return actual_total, entries
    except zipfile.BadZipFile as exc:
        raise ValueError(f"« {name} » est illisible ou n'est pas un classeur Excel valide.") from exc


def _stream_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, destination: Path,
                   budget: Dict[str, int]) -> None:
    actual = 0
    with zf.open(info) as source, destination.open("xb") as target:
        while chunk := source.read(1024 * 1024):
            actual += len(chunk)
            budget["temp_bytes"] += len(chunk)
            if budget["temp_bytes"] > MAX_TEMP_BYTES:
                raise ValueError(f"Le dépôt dépasse le plafond temporaire de {MAX_TEMP_BYTES} octets.")
            if actual > MAX_UNZIPPED:
                raise ValueError("Un membre d'archive dépasse le plafond décompressé pendant la lecture.")
            target.write(chunk)
    if actual != info.file_size:
        raise ValueError("Une entrée d'archive présente une taille déclarée incohérente.")


def expand_files(files: Iterable[Tuple[str, Source]], notes: List[str], depth: int = 0,
                 _budget: Optional[Dict[str, int]] = None, _temp_dir: Optional[Path] = None) -> List[Tuple[str, Source]]:
    """Expand archives to bounded temporary files; uploaded member bytes are never returned as one blob."""
    budget = _budget if _budget is not None else {"uncompressed": 0, "entries": 0, "temp_bytes": 0}
    out: List[Tuple[str, Source]] = []
    skipped: Dict[str, List[str]] = {}
    for name, src in files:
        if _skip(name):
            continue
        low = name.lower()
        if low.endswith(".zip"):
            if depth >= 2:
                notes.append(f"« {name} » : archive dans une archive dans une archive, ignorée.")
                continue
            if _temp_dir is None:
                raise RuntimeError("Temporary storage is required for archive extraction")
            expanded, uncompressed, entries = _unzip(name, src, notes, _temp_dir, budget)
            _account_archive_budget(budget, name, uncompressed, entries)
            out += expand_files(expanded, notes, depth + 1, budget, _temp_dir)
        elif low.endswith(TABLE_EXT):
            if low.endswith((".xlsx", ".xlsm")):
                uncompressed, entries = _validate_excel_archive(name, src)
                _account_archive_budget(budget, name, uncompressed, entries)
            out.append((name, src))
        elif low.endswith(".xls"):
            notes.append(f"« {name} » : ancien format Excel (.xls). Enregistrez-le en .xlsx ou en CSV.")
        else:
            skipped.setdefault(Path(low).suffix or "sans extension", []).append(name)
    for ext, names in skipped.items():
        if len(names) <= 3:
            notes += [f"« {n} » : ce n'est pas un tableau (CSV ou Excel), ignoré." for n in names]
        else:
            notes.append(f"{len(names)} fichiers {ext} (« {names[0]} »…) : ce ne sont pas des tableaux, ignorés.")
    return out


def _unzip(name: str, src: Source, notes: List[str], temp_dir: Path,
           budget: Dict[str, int]) -> Tuple[List[Tuple[str, Source]], int, int]:
    archive_source = src if isinstance(src, Path) else io.BytesIO(_load(src))
    try:
        with zipfile.ZipFile(archive_source) as zf:
            infos, total, entries = _validated_archive_infos(name, zf, check_ratio=True)
            out = []
            for index, info in enumerate(infos):
                shown = f"{Path(name).stem}/{info.filename}"
                low = info.filename.lower()
                if _skip(info.filename) or not (low.endswith(".zip") or low.endswith(TABLE_EXT)):
                    out.append((shown, src))
                    continue
                suffix = Path(info.filename).suffix[:16]
                destination = temp_dir / f"member-{uuid.uuid4().hex}-{index}{suffix}"
                _stream_member(zf, info, destination, budget)
                out.append((shown, destination))
            return out, total, entries
    except zipfile.BadZipFile as exc:
        raise ValueError(f"« {name} » n'est pas une archive ZIP lisible.") from exc


def read_tables(files: Iterable[Tuple[str, Source]]) -> Tuple[List[Table], List[str]]:
    notes: List[str] = []
    tables: List[Table] = []
    budget = {"uncompressed": 0, "entries": 0, "temp_bytes": 0, "rows": 0, "cells": 0}
    with tempfile.TemporaryDirectory(prefix="horizon-import-") as temporary:
        temp_dir = Path(temporary)
        staged = []
        for index, (name, source) in enumerate(files):
            if isinstance(source, Path):
                staged.append((name, source))
            else:
                path = temp_dir / f"source-{index}-{uuid.uuid4().hex}{Path(name).suffix[:16]}"
                path.write_bytes(_load(source))
                staged.append((name, path))
        flat = sorted(expand_files(staged, notes, _budget=budget, _temp_dir=temp_dir),
                      key=lambda x: x[0].lower())
        for name, src in flat:
            label = name.split("/", 1)[1] if "/" in name and name.split("/")[0] else name
            try:
                path = src if isinstance(src, Path) else None
                if path is None:
                    path = temp_dir / f"source-{uuid.uuid4().hex}"
                    path.write_bytes(_load(src))
                if name.lower().endswith((".xlsx", ".xlsm")):
                    sheet_report: List[Dict[str, Any]] = []
                    sheets = read_excel_path(path, budget, sheet_report)
                    if not sheets:
                        notes.append(f"« {label} » : aucun tableau trouvé dans le classeur.")
                    skipped = [x for x in sheet_report if not x.get("kept")]
                    if sheets and skipped:
                        notes.append(f"« {label} » : feuille(s) non lue(s) — " + " ; ".join(
                            f"« {x['name']} » ({x.get('reason', 'vide')})" for x in skipped) + ".")
                    kept = [x for x in sheet_report if x.get("kept")]
                    for (sheet, df, h), info in zip(sheets, kept):
                        t = Table(f"t{len(tables)}", f"{label} › {sheet}" if len(sheets) > 1 else label, df)
                        if h:
                            t.notes.append(f"{h} ligne(s) de titre au-dessus des en-têtes ignorée(s).")
                        t.notes += [a["message"] for a in info.get("anomalies", [])]
                        for column, n in (info.get("display_zeros") or {}).items():
                            t.notes.append(f"Colonne « {column} » : {n} nombre(s) affiché(s) avec des zéros initiaux "
                                           "dans Excel (ex. 00042) mais enregistré(s) sans (42).")
                        t.reading = {"format": "excel", "sheet": info, "sheets": len(sheet_report)}
                        tables.append(t)
                else:
                    df, profile = read_csv_profiled(path, budget, label) if ingestion_reader.enabled() else \
                        (_legacy_read_csv_path(path, budget)[0], None)
                    t = Table(f"t{len(tables)}", label, df)
                    if profile is not None:
                        if profile.encoding["name"] != "utf-8":
                            t.notes.append(f"Encodage {profile.encoding['label']} détecté et vérifié sur tout le fichier.")
                        t.notes += [a["message"] for a in profile.anomalies
                                    if a.get("severity") != "info" or a["code"].startswith("header.")]
                        t.notes += [f"Lecture à confirmer : {a['question']}" for a in profile.ambiguities]
                        t.reading = profile.summary()
                    tables.append(t)
            except ImportLimitError:
                raise
            except Exception as e:  # noqa: BLE001 — un fichier illisible n'empêche pas les autres
                notes.append(f"« {label} » illisible : {e}")
        for table in tables:
            _unpivot_dates(table)
    return tables, notes


# ---------------------------------------------------------------------------
# 2. Colonnes
# ---------------------------------------------------------------------------
def _by_unique(s: pd.Series, fn) -> pd.Series:
    """Applique `fn` aux valeurs distinctes seulement (3 M de lignes, ~2 000 dates distinctes)."""
    codes, uniq = pd.factorize(s, use_na_sentinel=True)
    if len(uniq) > 0.5 * len(s) or len(s) < 5000:
        return fn(s)
    conv = fn(pd.Series(uniq))
    out = conv.take(np.where(codes < 0, 0, codes)).reset_index(drop=True)
    out[codes < 0] = np.nan if not pd.api.types.is_datetime64_any_dtype(conv) else pd.NaT
    out.index = s.index
    return out


def parse_dates(s: pd.Series, order: Optional[str] = None) -> pd.Series:
    """Dates en Timestamp : objets date, numéros de série Excel, AAAA-MM-JJ, JJ/MM/AAAA. `order` : ordre
    jour/mois confirmé pour ce fichier (M03-L03, décision 2), sinon décidé par les valeurs ; les dates
    ambiguës sans réponse restent inconnues (NaT) et la question bloque l'import (D29 révisée)."""
    return _by_unique(s, lambda x: _parse_dates(x, order))


def window_order(cols: List[pd.Series], first, last, what: str = "ce fichier") -> Optional[str]:
    """Ordre jour/mois de dates qui DOIVENT tomber dans [first, last] (plan à venir, feuille à compléter :
    l'écran ne pose pas de question). Une lecture n'est retenue que si elle est la seule à placer toutes les
    dates ambiguës dans la fenêtre (hors de la période dans les deux lectures : None, rien à trancher,
    les lignes restent sans date) : l'autre est alors impossible, ce n'est pas un choix par défaut (L04-A,
    D32). Avant la fenêtre, une preuve par les valeurs du même fichier (« 31/03 » ne se lit que jour/mois),
    si elle va dans un seul sens. Les deux possibles, ou aucune : ValueError, l'utilisateur écrit ses dates en
    AAAA-MM-JJ. None : rien d'ambigu."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    amb, only = [], set()
    for s in cols:
        p0, pd_, pm = parse_dates(s), parse_dates(s, "day_first"), parse_dates(s, "month_first")
        m = p0.isna() & pd_.notna() & pm.notna() & (pd_ != pm)
        if m.any():
            amb.append((pd_[m], pm[m], s[m]))
        txt = s.astype(str).str.strip()
        slash = txt.str.match(r"^\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}")     # JJ/MM ou MM/JJ, pas AAAA-MM-JJ
        if (slash & pd_.notna() & pm.isna()).any():
            only.add("day_first")
        if (slash & pm.notna() & pd_.isna()).any():
            only.add("month_first")
    if not amb:
        return None
    if len(only) == 1:
        return only.pop()
    ok = [o for o, i in (("day_first", 0), ("month_first", 1))
          if all(((a[i] >= first) & (a[i] <= last)).all() for a in amb)]
    if len(ok) == 1:
        return ok[0]
    if not ok and not any((((a[i] >= first) & (a[i] <= last)).any()) for a in amb for i in (0, 1)):
        return None             # hors de la période dans les deux lectures : inutilisables de toute façon
    ex = ", ".join(f"« {v} »" for v in pd.unique(pd.concat([a[2] for a in amb]).astype(str))[:3])
    why = ("les deux lectures tombent dans la période attendue" if ok else
           "aucune des deux lectures ne tombe dans la période attendue")
    raise ValueError(f"Dates ambiguës dans {what} ({ex}) : elles peuvent se lire jour/mois ou mois/jour, et "
                     f"{why} (du {first:%d/%m/%Y} au {last:%d/%m/%Y}). Écrivez les dates au format AAAA-MM-JJ "
                     f"(par exemple {first:%Y-%m-%d}).")


def _parse_dates(s: pd.Series, order: Optional[str] = None) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce").dt.normalize()
    head = s.dropna().head(200)
    if len(head) and head.map(lambda v: hasattr(v, "year")).mean() > 0.9:
        return pd.to_datetime(s, errors="coerce").dt.normalize()
    txt = s.astype(str).str.strip()
    num = pd.to_numeric(txt, errors="coerce")
    if num.notna().mean() > 0.9 and num.between(20000, 80000).mean() > 0.9:      # série Excel
        return pd.to_datetime(num, unit="D", origin="1899-12-30", errors="coerce")
    if num.notna().mean() > 0.5:          # des nombres ne sont pas des dates
        return pd.Series(pd.NaT, index=s.index)
    # formats mêlés acceptés ligne à ligne (ERP qui change de format) ; colonne de dates si 90 %
    # des valeurs renseignées sont lues
    parsed, fmt = clean.parse_text_dates(txt, order)
    filled = s.notna() & (txt != "")
    # colonne de dates : 90 % des valeurs lues, ou lisibles dans les deux ordres en attendant la réponse
    if filled.any() and (parsed[filled].notna() | (fmt[filled] == "?")).mean() > 0.9:
        return parsed
    return pd.Series(pd.NaT, index=s.index)


def _one_date(h: str) -> Any:
    h = h.strip()
    if re.match(r"^\d{4}-\d{1,2}-\d{1,2}", h):
        return pd.to_datetime(h[:10], errors="coerce", format="%Y-%m-%d")
    if re.match(r"^\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}$", h.split(" ")[0]):
        return pd.to_datetime(h.split(" ")[0], errors="coerce", dayfirst=True)
    return pd.NaT


def _unpivot_dates(t: Table) -> None:
    """Tableau « une colonne par jour » (fréquent dans les exports Excel) → une ligne par jour."""
    heads = pd.Series([str(c) for c in t.df.columns])
    parsed = pd.Series([_one_date(h) for h in heads], dtype="datetime64[ns]")
    is_date = parsed.notna().to_numpy()
    if is_date.sum() < 4 or is_date.sum() < 0.5 * len(heads):
        return
    ids = [c for c, d in zip(t.df.columns, is_date) if not d]
    if not ids:
        return
    long = t.df.melt(id_vars=ids, value_vars=[c for c, d in zip(t.df.columns, is_date) if d],
                     var_name="_date_col", value_name="valeur")
    long.insert(0, "date", long.pop("_date_col").map(dict(zip(heads, parsed.dt.strftime("%Y-%m-%d")))))
    t.df = long
    t.notes.append(f"Tableau avec une colonne par jour ({int(is_date.sum())} jours) remis à plat.")


# les noms entiers ci-dessus restent reconnus tels quels, en plus de la lecture mot par mot
for _k, _syns in CONCEPTS.items():
    for _syn in _syns:
        colmatch.EXACT.setdefault(_syn, _k)


def guess_columns(df: pd.DataFrame, memory: Optional[Dict[str, str]] = None) -> Dict[str, Optional[str]]:
    """Information → colonne (voir src/workspace/colmatch.py)."""
    return guess_columns_scored(df, memory)[0]


def _memory_hints(memory: Any) -> List["ingestion_mapping.MemoryHint"]:
    """Mémoire reçue : ancienne forme (nom normalisé → information) ou indices de `memory.py`."""
    if not memory:
        return []
    if isinstance(memory, dict):
        return ingestion_mapping.legacy_hints(memory)
    return [m for m in memory if isinstance(m, ingestion_mapping.MemoryHint)]


def _spread(df: pd.DataFrame, n: int = 20000) -> pd.DataFrame:
    """Échantillon régulier qui garde l'ordre des lignes (la succession des dates sert de preuve)."""
    if len(df) <= n:
        return df
    return df.iloc[::int(np.ceil(len(df) / n))]


def propose_columns(df: pd.DataFrame, memory: Any = None):
    """(information → colonne, confiance, propositions, moteur) : moteur de mapping M03-L03."""
    proposal, engine = ingestion_mapping.propose_frame(_spread(df), _memory_hints(memory))
    out = proposal.mapping()
    # tableau remis à plat (une colonne par jour) : la valeur sans nom
    if "valeur" in df.columns and "valeur" not in out.values():
        out["_value"] = "valeur"
    return out, proposal.confidence(), proposal, engine


def guess_columns_scored(df: pd.DataFrame, memory: Any = None
                         ) -> Tuple[Dict[str, Optional[str]], Dict[str, float]]:
    """(information → colonne, information → confiance). Moteur de mapping M03-L03
    (src/ingestion/mapping.py) ; `HORIZON_INGESTION_READER=legacy` : ancien moteur (colmatch)."""
    if ingestion_reader.enabled():
        out, conf, _proposal, _engine = propose_columns(df, memory)
    else:
        if len(df) > 20000:
            df = df.sample(20000, random_state=0)
        out, conf = colmatch.match(df, parse_dates, memory if isinstance(memory, dict) else None)
    # tableau remis à plat : la valeur sans nom
    if "valeur" in df.columns and "valeur" not in out.values():
        out["_value"] = "valeur"
    return out, conf


# ---------------------------------------------------------------------------
# 3. Rôle
# ---------------------------------------------------------------------------
def _hint(name: str) -> Optional[str]:
    toks = _tokens(name)
    for role, words in FILE_HINTS.items():
        if any(t.startswith(w) for t in toks for w in words if len(w) > 2) or any(t == w for t in toks for w in words):
            return role
    return None


def classify(t: Table, g: Dict[str, Optional[str]]) -> Tuple[str, str]:
    """(rôle, explication en français courant)."""
    hint = _hint(t.name)
    dated = bool(g.get("date") or g.get("start"))
    prod, store = g.get("product_id"), g.get("store_id")
    if g.get("_value") and prod and dated:            # tableau remis à plat
        role = "stock" if hint == "stock" else "sales"
        g["stock" if role == "stock" else "quantity"] = g.pop("_value")
    if hint == "calendar" and not prod:
        return "other", "Calendrier d'événements : les jours fériés viennent de la question « pays »."
    if dated and prod:
        if g.get("quantity") and hint == "stock" and not g.get("stock"):
            g["stock"], g["quantity"] = g["quantity"], None
        if g.get("quantity") and g.get("date"):
            return "sales", "Une ligne par vente ou par jour : date, produit et quantité."
        if g.get("stock") and g.get("date"):
            return "stock", "Niveaux de stock datés, par produit."
        if g.get("price") and not g.get("promo"):
            return "prices", "Prix datés par produit."
        if g.get("promo") or (g.get("start") and g.get("end")) or hint == "promotions":
            return "promotions", "Promotions par produit, à des dates ou sur des périodes."
    if not dated and prod and t.df[prod].nunique() >= 0.95 * t.df[prod].notna().sum():
        return "catalog", "Liste d'articles (une ligne par produit), sans date."
    if not dated and store and not prod and t.df[store].nunique() >= 0.95 * t.df[store].notna().sum():
        return "stores", "Liste de magasins (une ligne par magasin), sans date."
    if dated and not prod:
        return "other", "Données datées sans produit (indicateur externe, fréquentation…) : non utilisées."
    return "other", "Aucune date ni quantité reconnue : non utilisé."


NEEDS = {"sales": ["date", "product_id", "quantity"], "stock": ["date", "product_id", "stock"],
         "prices": ["product_id", "price"], "promotions": ["product_id"],
         "catalog": ["product_id"], "stores": ["store_id"], "other": []}
USES = {"sales": ["date", "store_id", "product_id", "quantity", "price", "promo", "stock"],
        "stock": ["date", "store_id", "product_id", "stock"],
        "prices": ["date", "start", "end", "store_id", "product_id", "price"],
        "promotions": ["date", "start", "end", "store_id", "product_id", "promo"],
        "catalog": ["product_id", "product_label", "price"], "stores": ["store_id", "store_label"], "other": []}


# ---------------------------------------------------------------------------
# 4-6. Assemblage
# ---------------------------------------------------------------------------
def _key(s: pd.Series) -> pd.Series:
    def conv(x: pd.Series) -> pd.Series:
        # 12.0 (Excel) et 12 désignent le même code
        return x.astype(str).str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    return _by_unique(s, conv)


def _num(s: pd.Series, convention: Optional[str] = None) -> pd.Series:
    """Nombres d'une colonne : convention profilée sur la colonne entière (ING-09), valeurs non finies
    rejetées (ING-30), même lecture que l'import d'un fichier seul (ING-24)."""
    if not ingestion_reader.enabled():
        return _legacy_num(s)
    return ingestion_numbers.to_float_series(s, convention, strip_percent=True)


def _legacy_num(s: pd.Series) -> pd.Series:
    fast = pd.to_numeric(s, errors="coerce")
    if fast.notna().sum() >= s.notna().sum():
        return fast.astype(float)
    return _by_unique(s, lambda x: _to_number(x.astype(str).str.replace("%", "", regex=False)))


def _period(d: pd.Series) -> Optional[List[str]]:
    d = d.dropna()
    return [str(d.min().date()), str(d.max().date())] if len(d) else None


def _fr_date(s: str) -> str:
    return pd.Timestamp(s).strftime("%d/%m/%Y")


def _pct(x: float) -> str:
    return f"{x * 100:.0f} %".replace(".", ",")


def _int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def assemble(tables: List[Table], overrides: Optional[Dict[str, Any]] = None,
             memory: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Table de ventes canonique + rapport. `overrides` : {"roles": {id: rôle},
    "columns": {id: {concept: colonne}}, "split_by_file": bool|None}. `memory` : corrections
    retenues pour cette entreprise (nom de colonne normalisé → information).

    Les fichiers de même famille (mêmes en-têtes) sont lus une fois et convertis ensemble :
    des milliers de fichiers quotidiens coûtent à peine plus qu'un seul gros fichier."""
    ov = overrides or {}
    findings: List[Dict[str, str]] = []
    questions: List[Dict[str, Any]] = []
    info: List[Dict[str, Any]] = []
    entries: Dict[str, Dict[str, Any]] = {}
    names = {t.id: t.name for t in tables}

    # Colonnes : une reconnaissance par famille d'en-têtes, sur un échantillon de ses fichiers
    families: Dict[Tuple[str, ...], List[Table]] = {}
    for t in tables:
        families.setdefault(tuple(map(str, t.df.columns)), []).append(t)
    engine_on = ingestion_reader.enabled()
    guess_of = {}
    for cols, ts in families.items():
        sample = ts[0].df if len(ts) == 1 else pd.concat([x.df.head(2000) for x in ts[:50]], ignore_index=True)
        if engine_on:
            guess_of[cols] = propose_columns(sample, memory)
        else:
            guess_of[cols] = (*guess_columns_scored(sample, memory), None, None)
    confirm = ov.get("confirm") or {}
    numbers_by_table: Dict[str, Dict[str, str]] = {}
    orders_by_table: Dict[str, Dict[str, str]] = {}
    asked: Dict[str, Dict[str, Any]] = {}

    def ask(qid: str, q: Dict[str, Any], source: str) -> None:
        """Question bloquante d'une famille de fichiers (réponse valable pour les fichiers cités, pas d'autres)."""
        if qid in asked:
            asked[qid]["sources"].append(source)
            return
        asked[qid] = {**q, "id": qid, "blocking": True, "value": None, "sources": [source]}
        questions.append(asked[qid])

    batches: Dict[Tuple, List[Table]] = {}
    for t in tables:
        cols_key = tuple(map(str, t.df.columns))
        g0, conf, proposal, engine = guess_of[cols_key]
        family = families[cols_key][0].id          # questions de mapping : par famille d'en-têtes identiques
        g = dict(g0)
        conf = dict(conf)
        provisional: Dict[str, str] = {}
        accepted: set = set()                     # champs confirmés par une réponse à la question de rôle
        refused_notes: List[str] = []
        if proposal is not None:
            # champ requis écarté parce que douteux (« Sales » à deux décimales…) : question, jamais d'office
            for fld, col in proposal.pending.items():
                if g.get(fld):
                    continue
                q = next((x for x in proposal.questions if x["id"] == f"role:{fld}"), None)
                qid = f"{family}:role:{fld}"
                answer = confirm.get(qid)
                cid = proposal.column_id(col)
                if answer == cid:
                    g[fld], conf[fld] = col, 1.0
                    accepted.add(fld)
                elif answer is None and q is not None:
                    g[fld], conf[fld] = col, 0.0           # provisoire : l'import reste bloqué
                    provisional[fld] = qid
                    ask(qid, {"kind": "role", "field": fld, "column": col, "title": "Quantité ou montant ?"
                              if fld == "quantity" else "Colonne à confirmer", "text": q["question"],
                              "options": [{"value": o["value"], "label": o["label"]} for o in q["options"]]},
                        t.name)
        role, why = classify(t, g)
        if ov.get("roles", {}).get(t.id):
            role, why = ov["roles"][t.id], "Rôle choisi par vous."
        for k, v in (ov.get("columns", {}).get(t.id) or {}).items():
            if k in CONCEPTS:
                g[k] = v if v in t.df.columns else None
                conf[k] = 1.0                       # choisi par l'utilisateur
                provisional.pop(k, None)
        if engine is not None:
            # chaque colonne retenue est contrôlée : règle d'intégrité (refus) ou doute (confirmation)
            for k in USES[role]:
                col = g.get(k)
                if not col or k in provisional or k in accepted:
                    continue
                cid = proposal.column_id(col)
                chk = engine.check_pair(k, cid, proposal.fields) if cid else {"status": "refused",
                                                                              "reason": f"colonne « {col} » inconnue"}
                if chk["status"] == "refused":
                    refused_notes.append(chk["reason"])
                    g[k] = None
                elif chk["status"] == "confirm":
                    qid = f"{family}:{chk['id']}"
                    if confirm.get(qid) != "yes":
                        provisional[k] = qid
                        ask(qid, {"kind": "role", "field": k, "column": col, "title": "Colonne à confirmer",
                                  "text": chk["question"],
                                  "options": [{"value": "yes", "label": "Oui, c'est bien cela"}]}, t.name)
            # lecture : séparateur décimal et ordre des dates, propres à CE fichier (décision 2)
            for a in (t.reading or {}).get("ambiguities", []) if isinstance(t.reading, dict) else []:
                col = a.get("column")
                is_num = a.get("kind") == "number"
                used_here = col in {g.get(k) for k in (("quantity", "stock", "price") if is_num
                                                       else ("date", "start", "end")) if k in USES[role]}
                if not used_here:
                    continue
                # nombres : question par fichier. Dates ambiguës : une question pour les fichiers de la même
                # famille qui ne prouvent pas leur ordre (dossier de fichiers journaliers) ; la réponse ne vaut
                # que pour les fichiers cités, jamais pour un fichier qui prouve le contraire (ING-33, D29)
                qid = f"{t.id}:{a['id']}" if is_num else f"{family}:{a['id']}"
                answer = confirm.get(qid)
                allowed = {o["value"] for o in a.get("options", [])}
                if answer in allowed:
                    (numbers_by_table if is_num else orders_by_table).setdefault(t.id, {})[col] = answer
                else:
                    provisional[f"reading:{a['id']}"] = qid
                    ask(qid, {"kind": a.get("kind"), "column": col, "title": "Lecture à préciser",
                              "text": (f"Fichier « {t.name} » : " if is_num else "") + a["question"],
                              "options": [{k: o[k] for k in ("value", "label", "recommended") if k in o}
                                          for o in a.get("options", [])]},
                        t.name)
        used = {k: g.get(k) for k in USES[role] if g.get(k)}
        missing = [k for k in NEEDS[role] if not g.get(k)]
        if role == "promotions" and not (g.get("date") or g.get("start")):
            missing.append("date")
        entry = {"id": t.id, "name": t.name, "rows": len(t.df), "columns": [str(c) for c in t.df.columns],
                 "role": role, "role_label": ROLES[role], "why": why, "used": used, "notes": list(t.notes),
                 "reading": t.reading,
                 "confidence": {k: conf.get(k, 0.5) for k in used},
                 # fichiers de même nature (même rôle, mêmes colonnes) : affichés et corrigés ensemble
                 "group": role + "|" + "|".join(map(str, t.df.columns))}
        if proposal is not None:
            entry["mapping"] = {k: proposal.fields[k] for k in used if k in proposal.fields
                                and proposal.fields[k].get("column") == used[k]}
            entry["pending"] = sorted(provisional.values())
            entry["signatures"] = {c["name"]: c["signature"] for c in proposal.columns if c["name"] in used.values()}
            entry["notes"] += [f"Colonne écartée : {r}" for r in refused_notes]
            if proposal.memory.get("ignored"):
                entry["notes"] += [f"« {m['column']} » : {m['reason']}." for m in proposal.memory["ignored"]]
        if missing and role != "other":
            entry["problem"] = "Colonnes introuvables : " + ", ".join(missing) + ". Indiquez-les ou ignorez ce fichier."
            role = "other"
        info.append(entry)
        entries[t.id] = entry
        if role != "other":
            batches.setdefault((role, tuple(sorted((k, v) for k, v in g.items() if v))), []).append(t)

    std: Dict[str, List[pd.DataFrame]] = {r: [] for r in ROLES}
    cleaning: List[str] = []
    for (role, gitems), ts in batches.items():
        df = pd.concat([t.df.assign(_tid=t.id) for t in ts], ignore_index=True) if len(ts) > 1 \
            else ts[0].df.assign(_tid=ts[0].id)
        if role == "sales":     # export de caisse / ERP : doublons, annulations, tests, codes à unifier
            g = dict(gitems)
            cols = {k: g.get(k) for k in ("date", "store_id", "product_id", "quantity", "price", "promo")}
            cols["_tid"] = "_tid"
            df, notes = clean.clean_lines(df, cols)
            if g.get("date") and df[g["date"]].dtype == object:
                fmt = clean.date_formats(df[g["date"]])
                if "," in fmt:
                    notes.append(f"Dates écrites en plusieurs formats, toutes lues : {fmt}.")
            cleaning += notes
            for t in ts:
                entries[t.id]["notes"] += notes if len(ts) == 1 else []
        part = _standardize(df, dict(gitems), role, entries, numbers_by_table, orders_by_table)
        cleaning += part.attrs.pop("cleaning", [])
        std[role].append(part)
    if not std["sales"]:
        raise NoSalesError(
            "Aucun fichier de ventes reconnu (il faut au moins une date, un produit et une quantité). "
            "Indiquez quel fichier contient vos ventes.",
            {"tables": info, "findings": [], "questions": questions, "period": None, "rows": 0,
             "n_products": 0, "n_stores": 0})
    stack = {r: pd.concat(v, ignore_index=True) for r, v in std.items() if v}
    odd = clean.date_outliers(stack["sales"]["date"])
    if odd.any():
        years = sorted({str(y) for y in stack["sales"].loc[odd, "date"].dt.year.unique()})
        cleaning.append(f"{_int(odd.sum())} ligne(s) à date impossible, isolée(s) loin de l'historique "
                        f"({', '.join(years[:4])}) écartée(s) : date manquante ou mal saisie dans l'export.")
        stack["sales"] = stack["sales"][~odd]
    findings += [{"level": "info", "text": n} for n in cleaning]
    involved = {r: [names[i] for i in d["_tid"].unique()] for r, d in stack.items()}

    sales, q = _combine_sales(stack["sales"], names, ov.get("split_by_file"), findings)
    questions += q
    has_store = sales["store_id"].notna().any()

    # catalogue / magasins : rattachement par inclusion des valeurs
    for tid, cat in stack["catalog"].groupby("_tid", sort=False) if "catalog" in stack else []:
        sales = _attach_catalog(sales, cat, names[tid], findings)
    if "stock" in stack:
        sales = _attach_dated(sales, stack["stock"], "stock", has_store, findings, involved["stock"])
    if "prices" in stack:
        sales = _attach_prices(sales, stack["prices"], has_store, findings, involved["prices"])
    if "promotions" in stack:
        sales = _attach_promos(sales, stack["promotions"], has_store, findings, involved["promotions"])
    for tid, st in stack["stores"].groupby("_tid", sort=False) if "stores" in stack else []:
        sales = _attach_stores(sales, st, names[tid], findings)
    sales = _relabel(sales, findings)

    sales = sales.sort_values(["date", "store_id", "product_id"], kind="stable")
    out = sales.assign(date=sales["date"].dt.strftime("%Y-%m-%d"))
    out = out[[c for c in ["date", "store_id", "product_id", "quantity", "price", "on_promo", "stock"]
               if c in out.columns and (c != "store_id" or has_store)]]
    report = {"tables": info, "findings": findings, "questions": questions, "cleaning": cleaning,
              "blocking": [q["id"] for q in questions if q.get("blocking") and q.get("value") is None],
              "period": _period(sales["date"]), "rows": len(out),
              "n_products": int(sales["product_id"].nunique()),
              "n_stores": int(sales["store_id"].nunique()) if has_store else 1}
    return out.reset_index(drop=True), report


def _per_table(df: pd.DataFrame, answers: Dict[str, Dict[str, str]], col: str):
    """Lignes de chaque fichier, avec la réponse propre à ce fichier. Chaque fichier est lu séparément, même
    sans réponse : deux conventions (JJ/MM d'un côté, MM/JJ de l'autre) ne sont jamais tranchées ensemble."""
    tids = df["_tid"]
    for tid in pd.unique(tids):
        yield (answers.get(tid) or {}).get(col), (tids == tid)


def _standardize(df: pd.DataFrame, g: Dict[str, Optional[str]], role: str,
                 entries: Dict[str, Dict[str, Any]], conventions: Optional[Dict[str, Dict[str, str]]] = None,
                 orders: Optional[Dict[str, Dict[str, str]]] = None) -> pd.DataFrame:
    """Colonnes canoniques d'un lot de fichiers de même famille (colonne `_tid` = fichier d'origine).
    `conventions` / `orders` : réponses par fichier ({id du fichier: {colonne: réponse}}), jamais étendues
    aux autres fichiers du lot (M03-L03, décision 2)."""
    out = pd.DataFrame({"_tid": df["_tid"]}, index=df.index)
    promo_notes: List[str] = []
    conventions = conventions or {}
    orders = orders or {}
    for c in ("date", "start", "end"):
        if g.get(c) and c in USES[role]:
            parts = list(_per_table(df, orders, g[c]))
            if len(parts) == 1:
                out[c] = parse_dates(df[g[c]], parts[0][0])
            else:
                res = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
                for value, mask in parts:
                    res[mask] = parse_dates(df.loc[mask, g[c]], value).to_numpy()
                out[c] = res
    for c in ("store_id", "product_id"):
        if g.get(c) and c in USES[role]:
            out[c] = _key(df[g[c]])
    for c in ("quantity", "stock", "price"):
        if g.get(c) and c in USES[role]:
            if not ingestion_reader.enabled():
                out[c] = _num(df[g[c]])
                continue
            values = pd.Series(np.nan, index=df.index, dtype="float64")
            unresolved = non_finite = incompatible = 0
            for chosen, mask in _per_table(df, conventions, g[c]):
                parsed = ingestion_numbers.parse_series(df.loc[mask, g[c]],
                                                        chosen if chosen in ingestion_numbers.CONVENTIONS else None,
                                                        strip_percent=True)
                values[mask] = np.asarray(parsed.values, dtype="float64")
                unresolved += parsed.unresolved
                non_finite += parsed.profile.non_finite
                incompatible += parsed.incompatible
            out[c] = values
            problems = []
            if unresolved:
                problems.append(f"{_int(unresolved)} valeur(s) de « {g[c]} » ambiguë(s) (« 1.234 » = 1,234 "
                                "ou 1 234 ?) laissée(s) inconnue(s) : précisez le séparateur décimal")
            if non_finite:
                problems.append(f"{_int(non_finite)} valeur(s) non finie(s) (inf, NaN) dans "
                                f"« {g[c]} » rejetée(s)")
            if incompatible:
                problems.append(f"{_int(incompatible)} valeur(s) de « {g[c]} » incompatibles avec le "
                                "séparateur décimal choisi, laissée(s) inconnue(s)")
            for tid in df["_tid"].unique():
                entries[tid]["notes"] += [p_ + "." for p_ in problems]
    if g.get("promo") and "promo" in USES[role]:
        if role == "sales":     # même lecture que l'import d'un seul fichier (remise en %, valeurs impossibles)
            out["on_promo"], notes = clean.to_promo(df[g["promo"]], g["promo"])
            for tid in df["_tid"].unique():
                entries[tid]["notes"] += notes
            promo_notes = notes
        else:                   # calendrier de promotions : « 20 % » de remise = en promotion
            low = _by_unique(df[g["promo"]], lambda x: x.astype(str).str.strip().str.lower())
            val = (_num(df[g["promo"]]).fillna(1.0) > 0) * 1.0
            out["on_promo"] = np.where(low.isin(TRUE_WORDS), 1.0, np.where(low.isin(FALSE_WORDS), 0.0, val))
    for c in ("product_label", "store_label"):
        if g.get(c) and c in USES[role]:
            out[c] = _by_unique(df[g[c]], lambda x: x.astype(str).str.strip())
    if "date" in out:
        bad = out["date"].isna()
        for tid, n in out.loc[bad, "_tid"].value_counts().items():
            entries[tid]["notes"].append(f"{_int(n)} ligne(s) sans date lisible ignorée(s).")
        out = out[~bad]
        span = out.groupby("_tid")["date"].agg(["min", "max"])
        for tid, (a, b) in span.iterrows():
            entries[tid]["period"] = [str(a.date()), str(b.date())]
    if "product_id" in out:
        out = out[(out["product_id"] != "") & (out["product_id"].str.lower() != "nan")]
    out.attrs["cleaning"] = promo_notes
    return out


def _combine_sales(sales: pd.DataFrame, names: Dict[str, str], split_by_file: Optional[bool],
                   findings: List[Dict[str, str]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Ventes de tous les fichiers empilées ; une seule source par (jour, magasin, produit)."""
    questions: List[Dict[str, Any]] = []
    if "store_id" not in sales:
        sales["store_id"] = np.nan
    tids = list(sales["_tid"].unique())
    no_store = sales.groupby("_tid", sort=False)["store_id"].apply(lambda s: s.isna().all())
    nostore_ids = [t for t in tids if no_store[t]]
    if len(nostore_ids) >= 2:
        ov, same = _overlap(sales[sales["_tid"].isin(nostore_ids)])
        if ov > 0.2:
            recommended = same < 0.5
            questions.append({
                "id": "split_by_file",
                "title": "Un fichier par magasin ?",
                "text": (f"{len(nostore_ids)} fichiers de ventes sans colonne magasin couvrent les mêmes jours et "
                         f"produits ({_pct(ov)} en commun), avec "
                         + ("des chiffres différents." if recommended else "les mêmes chiffres.")),
                "options": [
                    {"value": True, "label": "Oui, chaque fichier correspond à un magasin",
                     "help": "Le nom du fichier devient le nom du magasin.", "recommended": recommended},
                    {"value": False, "label": "Non, ce sont des exports qui se recouvrent",
                     "help": "Les jours en double ne sont comptés qu'une fois.", "recommended": not recommended},
                ],
                "value": recommended if split_by_file is None else bool(split_by_file),
            })
            split_by_file = recommended if split_by_file is None else split_by_file
    if split_by_file and nostore_ids:
        stem = {t: Path(names[t].split(" › ")[0]).stem for t in nostore_ids}
        m = sales["_tid"].isin(nostore_ids)
        sales.loc[m, "store_id"] = sales.loc[m, "_tid"].map(stem)

    # priorité : le fichier qui va le plus loin dans le temps (export le plus récent), puis le nom
    last = sales.groupby("_tid")["date"].max()
    order = sorted(tids, key=lambda t: (last[t], names[t]), reverse=True)
    rank = {t: i for i, t in enumerate(order)}
    sales["_rank"] = sales["_tid"].map(rank)
    if len(tids) > 1:
        key = [sales["date"], sales["store_id"].fillna(""), sales["product_id"]]
        best = sales.groupby(key, sort=False)["_rank"].transform("min")
        drop = sales["_rank"] != best
        if drop.any():
            lost = sales[drop].assign(_winner=best[drop].map({i: t for t, i in rank.items()}))
            pairs = list(lost.groupby(["_tid", "_winner"]))
            for (src, win), g in pairs[:5]:
                a, b = _period(g["date"])
                findings.append({"level": "info", "text": (
                    f"« {names[src]} » recouvre « {names[win]} » du {_fr_date(a)} au {_fr_date(b)} : "
                    f"{_int(len(g))} ligne(s) en double ne sont comptées qu'une fois "
                    f"(gardé : « {names[win]} », qui va le plus loin dans le temps).")})
            if len(pairs) > 5:
                rest = sum(len(g) for _, g in pairs[5:])
                findings.append({"level": "info", "text": (
                    f"Et {len(pairs) - 5} autres recouvrements entre fichiers : {_int(rest)} ligne(s) en double "
                    "comptées une seule fois, en gardant à chaque fois le fichier qui va le plus loin dans le temps.")})
            sales = sales[~drop]
        shown = sorted(names[t] for t in tids)
        a, b = _period(sales["date"])
        findings.insert(0, {"level": "good", "text": (
            f"{_int(len(tids))} fichiers de ventes réunis ({', '.join('« ' + n + ' »' for n in shown[:4])}"
            f"{'…' if len(shown) > 4 else ''}) : du {_fr_date(a)} au {_fr_date(b)}.")})
    if sales["store_id"].notna().any() and sales["store_id"].isna().any():
        # M03-L04 : aucun magasin inventé (l'ancien « MAGASIN » pouvait se confondre avec un vrai magasin et
        # additionner des ventes de magasins différents). Les lignes restent sans magasin : l'import les met
        # en quarantaine et demande une décision ; rien n'est publié sans elle.
        n = int(sales["store_id"].isna().sum())
        findings.append({"level": "warning", "text": (
            f"{_int(n)} ligne(s) de ventes sans magasin, alors que les autres en ont un. Elles seront mises "
            "à part à l'import : indiquez leur magasin dans le fichier, ou écartez-les quand l'import vous le "
            "demandera.")})
    return sales.drop(columns=["_tid", "_rank"]), questions


def _overlap(df: pd.DataFrame) -> Tuple[float, float]:
    """Part des lignes (fichier, jour, produit) dont le jour et le produit figurent aussi dans un
    autre fichier, et part de ces clés partagées aux quantités identiques d'un fichier à l'autre.
    Calcul en une passe (et non fichier contre fichier)."""
    agg = df.groupby(["_tid", "date", "product_id"], sort=False)["quantity"].sum().reset_index()
    by_key = agg.groupby(["date", "product_id"], sort=False)["quantity"]
    files = by_key.transform("size")
    shared = files > 1
    if not shared.any():
        return 0.0, 0.0
    spread = (by_key.transform("max") - by_key.transform("min")).abs()
    same = (spread[shared] < 1e-9).mean()
    return float(shared.mean()), float(same)


def _attach_catalog(sales: pd.DataFrame, cat: pd.DataFrame, name: str, findings) -> pd.DataFrame:
    sold = pd.Index(sales["product_id"].unique())
    found = sold.isin(cat["product_id"].unique()).mean()
    if found < 0.3:
        findings.append({"level": "warning", "text": (
            f"Catalogue « {name} » : seuls {_pct(found)} des produits vendus y figurent ; non utilisé. "
            "Vérifiez la colonne du code article.")})
        return sales
    cat = cat.drop_duplicates("product_id", keep="last").set_index("product_id")
    added = []
    if "product_label" in cat:
        sales["_label"] = sales["product_id"].map(cat["product_label"])
        added.append("libellés")
    if "price" in cat and ("price" not in sales or sales["price"].isna().all()):
        # ING-19 (M03-L04) : le prix d'un catalogue est le prix ACTUEL. Le recopier sur tout l'historique
        # donnerait au passé un prix qu'il n'avait pas (covariable anachronique, fuite pour la prévision).
        # Il n'est donc pas appliqué : le prix de l'historique reste inconnu, et c'est dit.
        findings.append({"level": "info", "text": (
            f"Catalogue « {name} » : ses prix sont des prix actuels ; ils ne sont pas recopiés sur l'historique "
            "des ventes, dont le prix reste inconnu. Ajoutez le prix à vos lignes de ventes pour l'utiliser.")})
    findings.append({"level": "good" if found > 0.9 else "warning", "text": (
        f"Catalogue « {name} » relié : {_pct(found)} des produits vendus y sont trouvés"
        + (f" ; apporte : {', '.join(added)}." if added else "."))})
    return sales


def _attach_stores(sales: pd.DataFrame, st: pd.DataFrame, name: str, findings) -> pd.DataFrame:
    if not sales["store_id"].notna().any():
        return sales
    found = pd.Index(sales["store_id"].unique()).isin(st["store_id"].unique()).mean()
    if "store_label" in st and found > 0.8:
        sales["_slabel"] = sales["store_id"].map(st.drop_duplicates("store_id").set_index("store_id")["store_label"])
    findings.append({"level": "info", "text": (
        f"Liste de magasins « {name} » : {_pct(found)} des magasins vendus y figurent"
        + (" ; noms de magasins repris." if "_slabel" in sales else ".")
        + " Les autres informations (ville, type) ne sont pas encore utilisées.")})
    return sales


def _relabel(sales: pd.DataFrame, findings) -> pd.DataFrame:
    for col, lab, what in (("product_id", "_label", "produits"), ("store_id", "_slabel", "magasins")):
        if lab not in sales:
            continue
        pairs = sales[[col, lab]].dropna().drop_duplicates()
        pairs = pairs[pairs[lab].str.strip() != ""]
        if pairs.empty:
            sales = sales.drop(columns=lab)
            continue
        ambiguous = pairs[lab].duplicated(keep=False)
        name = pairs[lab].where(~ambiguous, pairs[lab] + " (" + pairs[col] + ")")
        mapping = dict(zip(pairs[col], name))
        sales[col] = sales[col].map(mapping).fillna(sales[col])
        sales = sales.drop(columns=lab)
        findings.append({"level": "info", "text": (
            f"Les {what} sont affichés par leur nom plutôt que par leur code"
            + (f" ({int(ambiguous.sum())} noms partagés : code ajouté entre parenthèses)."
               if ambiguous.any() else "."))})
    return sales


def _join_keys(sales: pd.DataFrame, other: pd.DataFrame, has_store: bool, what: str, names, findings):
    if has_store and "store_id" in other:
        return ["date", "store_id", "product_id"]
    if has_store and sales["store_id"].nunique() > 1:
        findings.append({"level": "warning", "text": (
            f"{what} ({', '.join('« ' + n + ' »' for n in names)}) sans colonne magasin alors que vous "
            "avez plusieurs magasins : impossible de savoir à quel magasin il s'applique, non utilisé.")})
        return None
    return ["date", "product_id"]


def _attach_dated(sales: pd.DataFrame, other: pd.DataFrame, col: str, has_store: bool, findings, names):
    keys = _join_keys(sales, other, has_store, "Le stock", names, findings)
    if keys is None:
        return sales
    other = other.dropna(subset=["date"]).groupby(keys, sort=False)[col].last()
    vals = pd.Series(other.reindex(pd.MultiIndex.from_frame(sales[keys])).to_numpy(), index=sales.index)
    if col in sales:
        vals = sales[col].where(sales[col].notna(), vals)
    sales[col] = vals
    rate = float(vals.notna().mean())
    detail = "" if rate > 0.9 else (" Les jours sans relevé restent inconnus (le stock n'est pas deviné entre "
                                    "deux inventaires).")
    findings.append({"level": "good" if rate > 0.5 else "warning", "text": (
        f"Stock ({', '.join('« ' + n + ' »' for n in names)}) relié aux ventes par date, "
        f"{'magasin et ' if 'store_id' in keys else ''}produit : connu pour {_pct(rate)} des jours de vente."
        + detail)})
    return sales


def _attach_prices(sales: pd.DataFrame, pr: pd.DataFrame, has_store: bool, findings, names):
    pr = pr.copy()
    if "date" not in pr and "start" in pr:
        pr["date"] = pr["start"]
    if "date" not in pr:                     # prix sans date : catalogue de prix
        pr["date"] = pd.Timestamp("1900-01-01")
    keys = _join_keys(sales, pr, has_store, "La grille de prix", names, findings)
    if keys is None:
        return sales
    by = [k for k in keys if k != "date"]
    pr = pr.dropna(subset=["date", "price"]).sort_values("date")
    left = sales.reset_index().sort_values("date")
    m = pd.merge_asof(left, pr[[*by, "date", "price"] + (["end"] if "end" in pr else [])].rename(
        columns={"price": "_p", "end": "_end"}), on="date", by=by, direction="backward")
    if "_end" in m:
        m.loc[m["_end"].notna() & (m["date"] > m["_end"]), "_p"] = np.nan
    p = m.set_index("index")["_p"].reindex(sales.index)
    before = sales["price"].notna().mean() if "price" in sales else 0.0
    sales["price"] = sales["price"].where(sales["price"].notna(), p) if "price" in sales else p
    rate = float(sales["price"].notna().mean())
    findings.append({"level": "good" if rate > 0.9 else "warning", "text": (
        f"Prix ({', '.join('« ' + n + ' »' for n in names)}) : à chaque vente, le dernier prix connu à cette date"
        f" ; prix connu pour {_pct(rate)} des jours de vente"
        + (" (les prix déjà présents dans les ventes sont gardés)." if before > 0 else "."))})
    return sales


def _attach_promos(sales: pd.DataFrame, pm: pd.DataFrame, has_store: bool, findings, names):
    pm = pm.copy()
    if "on_promo" not in pm:
        pm["on_promo"] = 1.0
    if "start" in pm and "end" in pm:          # périodes → jours
        pm = pm.dropna(subset=["start", "end"]).reset_index(drop=True)
        pm = pm[(pm["end"] >= pm["start"]) & ((pm["end"] - pm["start"]).dt.days <= 366)]
        days = [pd.date_range(a, b) for a, b in zip(pm["start"], pm["end"])]
        pm = pm.loc[pm.index.repeat([len(d) for d in days])].assign(
            date=np.concatenate([d.to_numpy() for d in days]) if days else np.array([], dtype="datetime64[ns]"))
    elif "date" not in pm and "start" in pm:
        pm["date"] = pm["start"]
    keys = _join_keys(sales, pm, has_store, "Le calendrier des promotions", names, findings)
    if keys is None:
        return sales
    flag = pm.dropna(subset=["date"]).groupby(keys, sort=False)["on_promo"].max()
    vals = pd.Series(flag.reindex(pd.MultiIndex.from_frame(sales[keys])).to_numpy(), index=sales.index)
    matched = int(vals.notna().sum())
    new = vals.fillna(0.0)
    sales["on_promo"] = np.maximum(sales["on_promo"].fillna(0.0), new) if "on_promo" in sales else new
    future = int((pm["date"] > sales["date"].max()).sum())
    who = ", ".join("« " + n + " »" for n in names)
    if not matched and future:
        findings.append({"level": "info", "text": (
            f"Promotions ({who}) : uniquement des dates postérieures à vos ventes ({_int(future)} jours). "
            "Elles ne servent pas à l'apprentissage : elles seront appliquées aux prévisions (plan des promotions, "
            "page Données).")})
        return sales
    findings.append({"level": "good" if matched else "warning", "text": (
        f"Promotions ({who}) : {_int(int((new > 0).sum()))} jour(s) de vente marqués en promotion"
        + (f" ; {_int(future)} jour(s) de promotion postérieurs à vos ventes, appliqués aux prévisions "
           "(plan des promotions, page Données)."
           if future else ".")
        + ("" if matched else " Aucune correspondance : vérifiez les codes produits."))})
    return sales
