"""Compléter le fichier d'une entreprise avec nos prévisions.

L'entreprise dépose un ou plusieurs fichiers (CSV, Excel, ZIP) : une ligne par produit, parfois
par magasin, avec une date ou une période (ou rien : les prochains jours), et une colonne de
quantités vide (« Quantité prévue », « Prévision »…). Elle récupère LE MÊME
fichier, même format, mêmes colonnes, mêmes lignes, même mise en forme pour Excel, avec cette
colonne remplie. Rien d'autre n'est modifié ; le fichier déposé est conservé tel quel.

Règles :
- M05-L01 (confinement STK-09) : une colonne destinée au réapprovisionnement (« Qté à commander »,
  « Commande », « Besoin », « Réassort », « Order », « Purchase »…) n'est JAMAIS remplie : une prévision
  moyenne de ventes n'est pas une quantité à commander (stock présent, commandes en cours et délais
  inconnus). La prévision va alors dans une colonne distincte « Prévision de ventes », avec un avertissement ;
- quantité d'une ligne = somme des prévisions quotidiennes sur sa période, pour son magasin
  (ou tous les magasins si la ligne n'en indique pas) ;
- période : la date de la ligne ; sinon du « début » à la « fin » ; sinon les `horizon` jours qui
  suivent les dernières ventes ;
- seuls les jours à venir sont prévus (jusqu'à MAX_DAYS jours après les dernières ventes) : une
  ligne passée ou trop lointaine reste vide, avec une remarque ;
- une cellule déjà remplie par l'entreprise n'est jamais écrasée ;
- produits et magasins sont reconnus comme dans les ventes : même code à la casse, aux espaces et
  aux zéros près (« 0042 » = « 42 »), ou code entre parenthèses (« Nom (code) »).

Ce module ne dépend pas du serveur : la prévision est fournie par une fonction
`forecast(H) -> DataFrame` (date, magasin, produit, pred) pour les H jours qui suivent.
"""
from __future__ import annotations

import csv
import io
import math
import re
import tempfile
import uuid
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.workspace import assemble as asm
from src.workspace import colmatch
from src.workspace.clean import _code_key

MAX_DAYS = 90                               # = src.inference.predict.MAX_HORIZON
NEW_COL = "Quantité prévue"
SALES_COL = "Prévision de ventes"           # colonne ajoutée quand une colonne de commande est refusée (STK-09)
NOTE_COL = "Remarque prévision"
FORECAST_WORDS = re.compile(r"pr[eé]vi|pr[eé]vu|pr[eé]di|forecast|estim|objectif|cible")
# noms normalisés (colmatch.norm : minuscules ASCII sans séparateur) d'une quantité de réapprovisionnement
REPLENISH_WORDS = re.compile(r"command|cde|cmd|reappro|approvision|reassort|reorder|order|purchase|achat|besoin|"
                             r"alivrer|alancer|bestell|pedido|encomenda")
REFUSED_NOTE = ("« {col} » n'a pas été remplie : c'est une colonne de commande, et une prévision de ventes n'est pas "
                "une quantité à commander (votre stock, vos commandes en cours et vos délais ne sont pas connus "
                "d'Horizon). La prévision est écrite dans la colonne « {dest} ».")
EXPECTED_WORDS = re.compile(r"attendu|pr[eé]vu par|votre|budget|plan")


class FillError(ValueError):
    """Message destiné à l'utilisateur."""


@dataclass
class Sheet:
    file: str                                   # nom du fichier déposé
    name: str                                   # « fichier.xlsx › Feuille » ou nom du fichier
    df: pd.DataFrame                            # valeurs brutes, colonnes = en-têtes
    kind: str                                   # "csv" ou "xlsx"
    sheet: Optional[str] = None                 # feuille Excel
    header_row: int = 0                         # ligne Excel des en-têtes (1 = première)
    rows: List[int] = field(default_factory=list)      # ligne Excel de chaque ligne de df
    cols: Dict[str, int] = field(default_factory=dict)  # colonne Excel de chaque en-tête
    sep: str = ";"


# ---------------------------------------------------------------------------
# Lecture (positions exactes : on réécrit dans le fichier d'origine)
# ---------------------------------------------------------------------------
def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def _read_csv(name: str, raw: bytes) -> Sheet:
    text, _ = asm._decode(raw)
    try:
        sep = csv.Sniffer().sniff(text[:65536].split("\n", 1)[0] + "\n", delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False, na_values=[""])
    df.columns = [str(c).strip() for c in df.columns]
    return Sheet(name, name, df, "csv", sep=sep)


def _read_xlsx(name: str, source, budget: Dict[str, int]) -> List[Sheet]:
    from openpyxl import load_workbook

    workbook_source = source if isinstance(source, Path) else io.BytesIO(asm._load(source))
    wb = load_workbook(workbook_source, read_only=True, data_only=True, keep_links=False)
    out = []
    try:
        if len(wb.worksheets) > asm.MAX_EXCEL_SHEETS:
            raise asm.ImportLimitError(f"Le classeur dépasse la limite de {asm.MAX_EXCEL_SHEETS} feuilles.")
        for ws in wb.worksheets:
            ws.reset_dimensions()
            grid = []
            for row_number, row in enumerate(ws.iter_rows(values_only=True), start=1):
                asm._count_cells(row, budget, row_number)
                grid.append(row)
            if not grid:
                continue
            block = pd.DataFrame(grid, dtype=object)
            trimmed = block.dropna(how="all").dropna(axis=1, how="all")
            if trimmed.shape[0] < 2:
                continue
            h = int(trimmed.index[asm._header_row(trimmed)])
            head = block.iloc[h]
            cols = {str(v).strip(): j + 1 for j, v in head.items() if not _blank(v)}
            if len(cols) < 2:
                continue
            body = block.iloc[h + 1:, [j - 1 for j in cols.values()]]
            body = body[~body.map(_blank).all(axis=1)]
            body.columns = list(cols)
            label = f"{name} › {ws.title}" if len(wb.worksheets) > 1 else name
            out.append(Sheet(name, label, body.reset_index(drop=True), "xlsx", ws.title, h + 1,
                             [int(i) + 1 for i in body.index], cols))
    finally:
        wb.close()
    return out


def read(files: Iterable[Tuple[str, Any]], temp_dir: Path
         ) -> Tuple[List[Sheet], Dict[str, Path], List[str]]:
    """Read tables from bounded temporary files; keep original XLSX files on disk for output."""
    notes: List[str] = []
    sheets: List[Sheet] = []
    raws: Dict[str, Path] = {}
    budget = {"uncompressed": 0, "entries": 0, "temp_bytes": 0, "rows": 0, "cells": 0}
    staged = []
    for index, (name, source) in enumerate(files):
        if isinstance(source, Path):
            staged.append((name, source))
        else:
            path = temp_dir / f"source-{index}-{uuid.uuid4().hex}{Path(name).suffix[:16]}"
            path.write_bytes(asm._load(source))
            staged.append((name, path))
    expanded = asm.expand_files(staged, notes, _budget=budget, _temp_dir=temp_dir)
    for name, source in sorted(expanded, key=lambda x: x[0].lower()):
        label = name.split("/", 1)[1] if "/" in name and name.split("/")[0] else name
        low = label.lower()
        try:
            path = source if isinstance(source, Path) else temp_dir / f"source-{uuid.uuid4().hex}{Path(name).suffix[:16]}"
            if not isinstance(source, Path):
                path.write_bytes(asm._load(source))
            if low.endswith((".xlsx", ".xlsm")):
                found = _read_xlsx(label, path, budget)
                if not found:
                    notes.append(f"« {label} » : aucun tableau trouvé dans le classeur.")
                raws[label] = path
            elif low.endswith(".xls"):
                notes.append(f"« {label} » : ancien format Excel (.xls). Enregistrez-le en .xlsx ou en CSV.")
                continue
            else:
                frame, _ = asm.read_csv_path(path, budget)
                frame.columns = [str(column).strip() for column in frame.columns]
                found = [Sheet(label, label, frame, "csv")]
            sheets.extend(found)
        except asm.ImportLimitError:
            raise
        except Exception as exc:  # noqa: BLE001 — un fichier illisible n'empêche pas les autres
            notes.append(f"« {label} » illisible : {exc}")
    return sheets, raws, notes


# ---------------------------------------------------------------------------
# Colonnes
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    product: Optional[str]
    store: Optional[str]
    date: Optional[str]
    start: Optional[str]
    end: Optional[str]
    fill: str                       # colonne à remplir
    created: bool                   # colonne ajoutée par nous
    expected: Optional[str]         # quantités indiquées par l'entreprise (comparaison)
    refused: List[str] = field(default_factory=list)   # colonnes de commande jamais remplies (STK-09)


def is_replenishment(col: Any) -> bool:
    """Nom de colonne destiné à une quantité de réapprovisionnement (commande, besoin, réassort…)."""
    return bool(REPLENISH_WORDS.search(colmatch.norm(col)))


def _fill_score(col: str) -> float:
    n = colmatch.norm(col)
    return (2.0 if FORECAST_WORDS.search(n) else 0.0) + colmatch.name_scores(col).get("quantity", 0.0)


def _free(name: str, taken) -> str:
    """Nom de colonne ajoutée qui n'écrase aucune colonne existante."""
    taken = {str(c).strip().lower() for c in taken}
    if name.lower() not in taken:
        return name
    k = 2
    while f"{name} ({k})".lower() in taken:
        k += 1
    return f"{name} ({k})"


def columns(df: pd.DataFrame, memory: Optional[Dict[str, str]] = None) -> Plan:
    empty = {c: df[c].map(_blank) for c in df.columns}
    full = [c for c in df.columns if not empty[c].all()]
    g, _ = asm.guess_columns_scored(df[full], memory) if full else ({}, {})
    used = {v for v in g.values() if v}
    # colonne à remplir : vide (ou en partie) et nommée comme une prévision / une quantité
    refused = [c for c in df.columns if c not in used and empty[c].any() and is_replenishment(c)]
    cands = [(c, _fill_score(c)) for c in df.columns if c not in used and empty[c].any() and c not in refused]
    # en partie remplie : seulement si son nom dit « prévision » (sinon ce sont peut-être des
    # quantités de l'entreprise, qu'on ne complète pas) ; vide : un nom de quantité suffit
    cands = [(c, s) for c, s in cands if s >= 2 or (s >= 0.7 and empty[c].all())]
    cands.sort(key=lambda t: (-t[1], -empty[t[0]].mean()))
    fill, created = ((cands[0][0], False) if cands
                     else (_free(SALES_COL if refused else NEW_COL, df.columns), True))
    expected = None
    q = g.get("quantity")
    if q and q != fill:
        expected = q
    else:
        for c in full:
            if c != fill and c not in used and c not in refused and colmatch.name_scores(c).get("quantity", 0) >= 0.7:
                expected = c
                break
    product = g.get("product_id") or g.get("product_label")
    return Plan(product, g.get("store_id") or g.get("store_label"), g.get("date"), g.get("start"),
                g.get("end"), fill, created, expected, refused)


# ---------------------------------------------------------------------------
# Rattachement aux séries connues
# ---------------------------------------------------------------------------
def _txt(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (pd.Timestamp,)):
        return str(v.date())
    return str(v).strip()


def _norm(x: str) -> str:
    return re.sub(r"\s+", " ", str(x).strip().lower())


class _Lookup:
    """Valeur d'un fichier → identifiant des ventes : identique, casse/espaces, code entre
    parenthèses (« Nom (code) »), même code aux zéros et séparateurs près."""

    def __init__(self, known: Iterable[str]):
        self.exact: Dict[str, str] = {}
        self.code: Dict[str, Optional[str]] = {}
        for k in known:
            k = str(k)
            forms = [k]
            m = re.search(r"\(([^()]+)\)\s*$", k)
            if m:
                forms += [m.group(1), k[:m.start()]]
            for f in forms:
                self.exact.setdefault(_norm(f), k)
                key = _code_key(f)
                if key:
                    # deux identifiants différents pour le même code : ambigu, on ne devine pas
                    self.code[key] = k if self.code.get(key, k) == k else None

    def __call__(self, v: Any) -> Optional[str]:
        if _blank(v):
            return None
        s = _txt(v)
        return self.exact.get(_norm(s)) or self.code.get(_code_key(s))


def _dates(s: Optional[pd.Series], order: Optional[str] = None) -> Optional[pd.Series]:
    if s is None:
        return None
    vals = s.where(~s.map(_blank))
    return asm.parse_dates(vals, order) if vals.notna().any() else pd.Series(pd.NaT, index=s.index)


# ---------------------------------------------------------------------------
# Calcul
# ---------------------------------------------------------------------------
@dataclass
class Result:
    values: pd.Series               # quantité par ligne (NaN = non remplie)
    notes: pd.Series                # remarque par ligne ("" = aucune)
    plan: Plan
    stats: Dict[str, Any]


def compute(sheet: Sheet, plan: Plan, forecast: Callable[[int], pd.DataFrame], data_end: pd.Timestamp,
            stores: List[str], products: List[str], horizon: int = 7, integer: bool = True) -> Result:
    df = sheet.df
    n = len(df)
    first = pd.Timestamp(data_end) + pd.Timedelta(days=1)
    prod_of = _Lookup(products)
    store_of = _Lookup(stores) if stores else None
    praw = df[plan.product] if plan.product else pd.Series([None] * n)
    pids = praw.map(prod_of)
    sraw = df[plan.store] if plan.store else pd.Series([None] * n)
    sids = sraw.map(store_of) if store_of else pd.Series([None] * n)
    # jour/mois ambigu : lu seulement si une seule lecture tombe dans les jours à venir (asm.window_order)
    dcols = [df[c].where(~df[c].map(_blank)) for c in (plan.date, plan.start, plan.end) if c]
    order = asm.window_order([c for c in dcols if c.notna().any()], first,
                             pd.Timestamp(data_end) + pd.Timedelta(days=MAX_DAYS), what=f"« {sheet.name} »")
    d = _dates(df[plan.date], order) if plan.date else None
    a = _dates(df[plan.start], order) if plan.start else None
    b = _dates(df[plan.end], order) if plan.end else None

    # période de chaque ligne, en jours depuis les dernières ventes (1 = lendemain)
    lo = np.full(n, 1, dtype=np.int64)
    hi = np.full(n, int(horizon), dtype=np.int64)
    if d is not None:
        has = d.notna().to_numpy()
        off = ((d - first).dt.days + 1).to_numpy()
        lo[has], hi[has] = off[has], off[has]
    if a is not None or b is not None:
        sa = (((a - first).dt.days + 1).to_numpy() if a is not None else np.full(n, np.nan))
        sb = (((b - first).dt.days + 1).to_numpy() if b is not None else np.full(n, np.nan))
        both = ~np.isnan(sa) | ~np.isnan(sb)
        only_d = d.notna().to_numpy() if d is not None else np.zeros(n, bool)
        sel = both & ~only_d
        lo[sel] = np.where(np.isnan(sa[sel]), 1, sa[sel])
        # début seul : `horizon` jours à partir du début ; fin seule : du lendemain des ventes à la fin
        hi[sel] = np.where(np.isnan(sb[sel]), np.where(np.isnan(sa[sel]), horizon, sa[sel] + horizon - 1), sb[sel])
    notes = np.array([""] * n, dtype=object)
    values = np.full(n, np.nan)
    existing = df[plan.fill].map(lambda v: not _blank(v)).to_numpy() if not plan.created else np.zeros(n, bool)
    empty_line = praw.map(_blank).to_numpy()

    unknown_p = (~empty_line) & pids.isna().to_numpy()
    # entreprise sans magasins (une seule clé de série) : la colonne magasin du fichier est ignorée
    store_given = ~sraw.map(_blank).to_numpy() if plan.store and stores else np.zeros(n, bool)
    unknown_s = store_given & sids.isna().to_numpy()
    notes[unknown_p] = "Produit absent de vos ventes : pas de prévision."
    notes[~unknown_p & unknown_s] = "Magasin absent de vos ventes : pas de prévision."
    bad_period = hi < lo
    past = hi < 1
    # période qui dépasse la limite : une somme partielle serait prise pour le total de la période
    far = hi > MAX_DAYS
    ok = ~empty_line & ~unknown_p & ~unknown_s & ~existing & ~bad_period & ~past & ~far
    notes[~empty_line & ~unknown_p & ~unknown_s & bad_period] = "Période invalide (fin avant début)."
    notes[~empty_line & ~unknown_p & ~unknown_s & ~bad_period & past] = \
        "Période déjà passée : elle est dans vos ventes, pas dans nos prévisions."
    notes[~empty_line & ~unknown_p & ~unknown_s & ~bad_period & ~past & far] = \
        f"Va au-delà de {MAX_DAYS} jours après vos dernières ventes : non prévu (une partie seulement serait comptée)."
    cut_lo = ok & (lo < 1)
    notes[cut_lo] = "Période en partie passée : seuls les jours à venir sont comptés."
    lo, hi = np.clip(lo, 1, MAX_DAYS), np.clip(hi, 1, MAX_DAYS)

    stats: Dict[str, Any] = {"rows": int((~empty_line).sum()), "filled": 0,
                             "kept": int((existing & ~empty_line).sum()),
                             "unknown_products": int(unknown_p.sum()),
                             "unknown_stores": int((~unknown_p & unknown_s).sum()),
                             "not_forecast": 0, "examples_unknown": sorted({_txt(v) for v in praw[unknown_p]})[:5]}
    if ok.any():
        H = int(hi[ok].max())
        per = forecast(H)
        per = per[(per["h"] >= 1) & (per["h"] <= H)]
        # cumuls par (magasin, produit) et par produit : somme d'une période = 2 lectures
        days = np.arange(1, H + 1)
        sp = per.pivot_table(index=["store", "product"], columns="h", values="pred", aggfunc="sum").reindex(
            columns=days, fill_value=0.0).fillna(0.0)
        pp = sp.groupby(level="product").sum()
        csp = np.concatenate([np.zeros((len(sp), 1)), np.cumsum(sp.to_numpy(), 1)], 1)
        cpp = np.concatenate([np.zeros((len(pp), 1)), np.cumsum(pp.to_numpy(), 1)], 1)
        ip = {k: i for i, k in enumerate(pp.index)}
        isp = {k: i for i, k in enumerate(sp.index)}
        for i in np.flatnonzero(ok):
            p, s = pids.iat[i], sids.iat[i]
            if s is not None:
                j = isp.get((s, p))
                row = csp[j] if j is not None else None
            else:
                j = ip.get(p)
                row = cpp[j] if j is not None else None
            if row is None:
                notes[i] = "Ce produit n'est pas vendu dans ce magasin : pas de prévision."
                continue
            values[i] = row[hi[i]] - row[lo[i] - 1]
        if integer:
            # unités entières : arrondi au plus proche à partir de 1 ; en dessous, une décimale
            # (0,4 arrondi à 0 ferait croire qu'aucune vente n'est attendue)
            values = np.where(values >= 1, np.floor(values + 0.5), np.round(values, 1))
        else:
            values = np.round(values, 2)
    filled = ~np.isnan(values)
    stats["filled"] = int(filled.sum())
    stats["not_forecast"] = int((~empty_line & ~filled & ~existing).sum())
    stats["total"] = float(np.nansum(values))
    if filled.any():
        fl, fh = lo[filled], hi[filled]
        stats["max_day"] = int(fh.max())
        stats["period"] = [str((first + pd.Timedelta(days=int(fl.min()) - 1)).date()),
                           str((first + pd.Timedelta(days=int(fh.max()) - 1)).date())]
    if plan.expected:
        def num(v):
            return None if _blank(v) else str(v).replace(",", ".").replace("\u00a0", "").replace(" ", "")
        exp = pd.to_numeric(df[plan.expected].map(num), errors="coerce").to_numpy()
        both = filled & ~np.isnan(exp)
        if both.any():
            stats["expected"] = {"column": plan.expected, "rows": int(both.sum()),
                                 "theirs": float(exp[both].sum()), "ours": float(values[both].sum())}
    return Result(pd.Series(values), pd.Series(notes), plan, stats)


# ---------------------------------------------------------------------------
# Écriture (même format que le fichier déposé)
# ---------------------------------------------------------------------------
def _fmt(v: float, decimal: str) -> str:
    if np.isnan(v):
        return ""
    s = str(int(v)) if float(v).is_integer() else f"{round(float(v), 2):g}"
    return s.replace(".", decimal)


def write_csv(sheet: Sheet, res: Result, destination: Optional[Path] = None) -> Optional[bytes]:
    df = sheet.df.copy()
    dec = "," if sheet.sep == ";" else "."
    col = res.plan.fill
    new = res.values.map(lambda v: _fmt(v, dec))
    if res.plan.created:
        df[col] = new.to_numpy()
    else:
        keep = df[col].map(lambda v: not _blank(v))
        df[col] = np.where(keep, df[col], new.to_numpy())
    if (res.notes != "").any():
        df[_free(NOTE_COL, df.columns)] = res.notes.to_numpy()
    if destination is not None:
        df.to_csv(destination, index=False, sep=sheet.sep, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")
        return None
    buf = io.StringIO()
    df.to_csv(buf, index=False, sep=sheet.sep, quoting=csv.QUOTE_MINIMAL)
    return ("﻿" + buf.getvalue()).encode("utf-8")


def write_xlsx(raw, done: List[Tuple[Sheet, Result]], name: str,
               destination: Optional[Path] = None) -> Optional[bytes]:
    from openpyxl import load_workbook

    workbook_source = raw if isinstance(raw, Path) else io.BytesIO(asm._load(raw))
    wb = load_workbook(workbook_source, keep_vba=name.lower().endswith(".xlsm"))
    try:
        for sheet, res in done:
            ws = wb[sheet.sheet]
            last = max(sheet.cols.values())

            def add(title: str, at: int) -> int:
                src = ws.cell(row=sheet.header_row, column=last)
                c = ws.cell(row=sheet.header_row, column=at, value=title)
                if src.has_style:
                    for attr in ("font", "fill", "border", "alignment"):
                        setattr(c, attr, copy(getattr(src, attr)))
                letter = c.column_letter
                ws.column_dimensions[letter].width = max(ws.column_dimensions[letter].width or 0, len(title) + 4)
                return at

            col = sheet.cols.get(res.plan.fill) if not res.plan.created else add(res.plan.fill, last + 1)
            note_col = None
            if (res.notes != "").any():
                note_col = add(_free(NOTE_COL, list(sheet.cols) + [res.plan.fill]), max(last, col) + 1)
            for k, r in enumerate(sheet.rows):
                v = res.values.iat[k]
                cell = ws.cell(row=r, column=col)
                if not np.isnan(v) and _blank(cell.value):
                    cell.value = int(v) if float(v).is_integer() else float(v)
                if note_col and res.notes.iat[k]:
                    ws.cell(row=r, column=note_col, value=res.notes.iat[k])
        if destination is not None:
            wb.save(destination)
            return None
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()
    finally:
        wb.close()


def output_name(name: str) -> str:
    p = Path(name.replace("\\", "/").split("/")[-1])
    return f"{p.stem}_previsions{p.suffix if p.suffix.lower() in ('.xlsx', '.xlsm') else '.csv'}"


# ---------------------------------------------------------------------------
# Tout ensemble
# ---------------------------------------------------------------------------
def fill_files(files: Iterable[Tuple[str, Any]], forecast: Callable[[int], pd.DataFrame], data_end,
               stores: List[str], products: List[str], horizon: int = 7, integer: bool = True,
               memory: Optional[Dict[str, str]] = None, output_dir: Optional[Path] = None):
    """Fill uploaded files inside a temporary scope; optionally write outputs directly to disk."""
    with tempfile.TemporaryDirectory(prefix="horizon-fill-") as temporary:
        return _fill_files(files, forecast, data_end, stores, products, horizon, integer, memory,
                           Path(temporary), output_dir)


def _fill_files(files: Iterable[Tuple[str, Any]], forecast: Callable[[int], pd.DataFrame], data_end,
                stores: List[str], products: List[str], horizon: int, integer: bool,
                memory: Optional[Dict[str, str]], temporary: Path, output_dir: Optional[Path]):
    sheets, raws, notes = read(files, temporary)
    report: Dict[str, Any] = {"files": [], "notes": notes, "horizon": int(horizon),
                              "data_end": str(pd.Timestamp(data_end).date())}
    by_file: Dict[str, List[Tuple[Sheet, Result]]] = {}
    for sh in sheets:
        entry: Dict[str, Any] = {"name": sh.name, "file": sh.file}
        report["files"].append(entry)
        plan = columns(sh.df, memory)
        keys = ("product", "store", "date", "start", "end", "fill", "expected")
        entry["columns"] = {k: getattr(plan, k) for k in keys if getattr(plan, k)}
        entry["created"] = plan.created
        if plan.refused:
            entry["refused_order_columns"] = list(plan.refused)
            entry["warning"] = " ".join(REFUSED_NOTE.format(col=c, dest=plan.fill) for c in plan.refused)
        if not plan.product:
            entry["problem"] = "Aucune colonne de produits reconnue (code ou nom de produit) : tableau ignoré."
            continue
        res = compute(sh, plan, forecast, data_end, stores, products, horizon, integer)
        entry.update(res.stats)
        by_file.setdefault(sh.file, []).append((sh, res))
    if not by_file:
        problems = [f"« {e['name']} » : {e['problem']}" for e in report["files"] if e.get("problem")]
        raise FillError(" ".join(problems + notes) or "Aucun tableau lisible dans ce dépôt.")
    outputs = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    for name, done in by_file.items():
        output = output_name(name)
        destination = output_dir / output if output_dir is not None else None
        if name.lower().endswith((".xlsx", ".xlsm")):
            result = write_xlsx(raws[name], done, name, destination)
        else:
            result = write_csv(*done[0], destination=destination)
        outputs.append(output if destination is not None else (output, result))
    return outputs, report


def template(series: pd.DataFrame, data_end, horizon: int = 7) -> str:
    """Modèle CSV : une ligne par série (magasin, produit), période = les `horizon` prochains jours,
    colonne « Quantité prévue » vide."""
    first = pd.Timestamp(data_end) + pd.Timedelta(days=1)
    last = first + pd.Timedelta(days=int(horizon) - 1)
    out = pd.DataFrame({"Magasin": series["store"].astype(str), "Produit": series["product"].astype(str),
                        "Du": first.strftime("%d/%m/%Y"), "Au": last.strftime("%d/%m/%Y"), NEW_COL: ""})
    buf = io.StringIO()
    out.to_csv(buf, index=False, sep=";")
    return "﻿" + buf.getvalue()
