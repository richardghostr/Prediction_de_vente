"""Import guidé de l'historique de ventes d'une entreprise.

1. `suggest_mapping` propose une correspondance colonnes du fichier → champs
   attendus ; l'utilisateur la confirme (rien n'est deviné en silence).
2. `normalize` produit un historique quotidien canonique :
   - lignes multiples d'un même jour/produit (tickets, retours) agrégées :
     quantité sommée, prix moyen pondéré par les quantités, promo max, stock = dernière valeur ;
   - total journalier négatif (plus de retours que de ventes) → quantité inconnue ;
   - jours absents : « zéro vente » (exports qui n'écrivent que les jours vendus)
     ou « inconnus », au choix explicite de l'utilisateur ;
   chaque transformation est comptée et reportée dans `notes`.
3. `plan_splits` découpe chronologiquement selon la durée d'historique (les
   dernières semaines = test, les précédentes = validation) et adapte la config.
4. `ingest` enchaîne le tout dans un espace : fichier déposé conservé tel quel,
   configuration générée, empreintes, audit qualité.
"""
from __future__ import annotations

import json
import re
import shutil
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.config import DEFAULT_CONFIG, load_config
from src.data.load import DataValidationError, import_sources, validate_frame, verify_checksums
from src.data.quality import quality_report
from src.ingestion.exact import factorize as exact_factorize
from src.workspace import clean
from src.workspace import settings as user_settings
from src.workspace import settings_guard
from src.workspace import versions
from src.workspace.dataset_ops import initialize_historical
from src.workspace.publish import ImportTransaction
from src.workspace.store import Workspace, atomic_write_text

# champ canonique : (libellé, obligatoire, synonymes reconnus)
FIELDS: Dict[str, Tuple[str, bool, List[str]]] = {
    "date": ("Date", True, ["date", "jour", "day", "ds", "fecha", "datevente", "orderdate", "salesdate"]),
    "product_id": ("Produit / article / famille", True,
                   ["productid", "product", "produit", "article", "item", "itemid", "itemnbr", "sku", "ean",
                    "family", "famille", "codearticle", "reference"]),
    "quantity": ("Quantité vendue (unités)", True,
                 ["quantity", "quantite", "qty", "qte", "units", "unitsales", "sales", "ventes", "volume"]),
    "store_id": ("Magasin (facultatif)", False,
                 ["storeid", "store", "storenbr", "magasin", "shop", "boutique", "site", "pointdevente"]),
    "price": ("Prix unitaire (facultatif)", False, ["price", "prix", "unitprice", "prixunitaire", "sellprice"]),
    "on_promo": ("Promotion (facultatif)", False,
                 ["onpromo", "promo", "promotion", "onpromotion", "ispromo", "enpromo"]),
    "stock": ("Stock fin de journée (facultatif)", False,
              ["stock", "stocklevel", "inventory", "onhand", "stockfin", "stockfinjournee"]),
}
SINGLE_STORE = "__single__"          # D01 / ING-25 : magasin implicite, jamais un vrai code
MIN_DAYS = 140
# ING-24 (M03-L04) : un seul vocabulaire oui/non, celui du nettoyage (aucune copie divergente possible)
TRUE_WORDS = clean.TRUE_WORDS
PROVENANCE = ("_source", "_record")    # colonnes de provenance d'une table assemblée (M03-L05)
FALSE_WORDS = clean.FALSE_WORDS


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def suggest_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    """Correspondance proposée (champ → colonne du fichier), sur noms exacts normalisés."""
    by_norm = {_norm(c): c for c in columns}
    used, out = set(), {}
    for field, (_, _, synonyms) in FIELDS.items():
        out[field] = None
        for syn in [field.replace("_", ""), *synonyms]:
            col = by_norm.get(syn)
            if col is not None and col not in used:
                out[field] = col
                used.add(col)
                break
    return out


# ---------------------------------------------------------------------------
def _to_number(s: pd.Series, convention: Optional[str] = None) -> pd.Series:
    """Nombres d'une colonne (lecteur M03-L02 : convention profilée sur la colonne, non finis rejetés)."""
    from src.ingestion import numbers, reader
    if reader.enabled():
        return numbers.to_float_series(s, convention)
    return _legacy_to_number(s)


def _legacy_to_number(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        s = s.astype(str).str.strip().str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
        s = s.str.replace(",", ".", regex=False).replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(s, errors="coerce")


def _parse_dates(s: pd.Series, order: Optional[str] = None) -> Tuple[pd.Series, str]:
    """Dates d'un fichier, formats mêlés acceptés ligne à ligne (voir clean.parse_text_dates).
    `order` : ordre jour/mois confirmé par l'utilisateur (« day_first » / « month_first »)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s).dt.normalize(), "date"
    codes, uniq = exact_factorize(s.astype(str).str.strip())    # valeurs distinctes seulement
    parsed, fmt = clean.parse_text_dates(pd.Series(uniq), order=order)
    out = pd.Series(parsed.to_numpy()[codes], index=s.index)
    rows = pd.Series(fmt.to_numpy()[codes])                     # format de chaque ligne
    ambiguous = int((rows == "?").sum())
    if ambiguous:
        # lisibles dans les deux ordres, sans ordre confirmé : jamais choisies, jamais écartées (ING-21, D29)
        raise DataValidationError(
            f"{ambiguous} date(s) peuvent se lire jour/mois ou mois/jour (aucun jour ne dépasse 12) : "
            "précisez l'ordre des dates avant l'import.")
    return out, clean.describe_formats(rows[(rows != "") & (rows != "?")].value_counts().to_dict()) or "inconnu"


def _numbers(s: pd.Series, convention: Optional[str], what: str, notes: List[str]) -> pd.Series:
    """Nombres d'une colonne + constats : non finis rejetés (ING-30), ambiguïtés non tranchées (ING-09)."""
    from src.ingestion import numbers, reader
    if not reader.enabled():
        return _legacy_to_number(s)
    parsed = numbers.parse_series(s, convention)
    if parsed.profile.non_finite:
        notes.append(f"{clean._int(parsed.profile.non_finite)} valeur(s) de {what} non finie(s) (inf, NaN…) "
                     "rejetée(s) : laissée(s) inconnue(s).")
    if parsed.unresolved:
        notes.append(f"{clean._int(parsed.unresolved)} valeur(s) de {what} ambiguë(s) (« 1.234 » : 1,234 ou 1 234 ?) "
                     "laissée(s) inconnue(s) faute de séparateur décimal confirmé.")
    if parsed.incompatible:
        notes.append(f"{clean._int(parsed.incompatible)} valeur(s) de {what} incompatible(s) avec le séparateur "
                     "décimal confirmé : laissée(s) inconnue(s).")
    return parsed.values


def detect_period(dates: pd.Series) -> Optional[str]:
    """« hebdomadaires » ou « mensuelles » si les dates DISTINCTES du fichier sont espacées d'au moins
    6 jours ET tombent presque toutes sur un même jour (de semaine ou du mois), sinon None.
    Des ventes quotidiennes rares (un produit vendu une fois par semaine, à des jours variables)
    ne sont pas des données hebdomadaires : elles restent acceptées."""
    d = pd.Series(pd.to_datetime(dates).dropna().unique()).sort_values()
    if len(d) < 4 or d.diff().dt.days.median() < 6:
        return None
    if d.dt.dayofweek.value_counts(normalize=True).iloc[0] >= 0.8:
        return "hebdomadaires"
    if d.dt.day.value_counts(normalize=True).iloc[0] >= 0.8 or d.dt.is_month_end.mean() >= 0.8:
        return "mensuelles"
    return None


class QualityDecisionRequired(DataValidationError):
    """L'import attend des décisions (anomalies sans option par défaut) : rien n'est publié."""

    def __init__(self, message: str, report: Dict[str, Any]):
        super().__init__(message)
        self.report = report


def decision_ids(report: Dict[str, Any], choices: Dict[str, str]) -> Dict[str, str]:
    """{règle : option} → {identifiant d'anomalie : option} pour les anomalies de CE rapport (une règle peut
    viser plusieurs colonnes : chacune reçoit l'option). Aucune option n'est validée ici : `normalize` le fait."""
    out = {a["id"]: choices[a["rule_id"]] for a in report.get("anomalies", []) if a["rule_id"] in choices}
    missing = set(choices) - {a["rule_id"] for a in report.get("anomalies", [])}
    if missing:
        raise KeyError(f"règle(s) absente(s) du rapport : {sorted(missing)}")
    return out


def normalize_with(raw: pd.DataFrame, mapping: Dict[str, Optional[str]], choices: Dict[str, str],
                   **kw) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """`normalize` avec des décisions données par règle (scripts, tests, recette) : calcule le rapport, puis
    applique ces décisions — et seulement elles."""
    _, first = normalize(raw, mapping, require_decisions=False, **kw)
    return normalize(raw, mapping, decisions=decision_ids(first["data_quality"], choices), **kw)


TEST_COLUMN_WORDS = ("statut", "status", "etat", "state", "ref", "commande", "order", "ticket", "note",
                     "comment", "type", "source", "canal", "channel", "libelle commande")
UNREADABLE_DATES_BLOCKER = 0.20        # au-delà : colonne mal choisie ou mal lue (structurel, BLOCKER)


# M03-L08 (ING-34) : caractères de contrôle invisibles, jamais légitimes dans un code magasin ou produit. Le NUL
# fait confondre deux codes par pandas (« M1\x00 » == « M1 ») ; \x1c-\x1f servent de séparateurs internes
# (empreintes série × mois). Refus explicite plutôt qu'une fusion silencieuse ou une collision de clés.
# Tabulation et fins de ligne restent admises (aucune collision ; débuts et fins de cellule déjà retirés).
# Caractères de contrôle (C0 sauf tabulation et fins de ligne, DEL, C1) : refusés dans un identifiant, même en
# bord de cellule. `str.strip()` retire aussi \x0b, \x0c, \x1c-\x1f et \x85 : « M1\x1f » serait devenu « M1 »
# et aurait fusionné en silence avec le vrai « M1 ». Seuls espace, tabulation, CR et LF restent tolérés en bord.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_EDGE_BLANKS = " \t\r\n"


def _control_values(s: pd.Series) -> List[str]:
    if s.dtype != object:
        return []
    try:
        stripped = s.str.strip(_EDGE_BLANKS)
        hit = stripped.str.contains(_CONTROL, na=False)
    except AttributeError:                              # aucune chaîne dans la colonne
        return []
    return [repr(v)[1:-1] for v in pd.unique(stripped[hit].to_numpy(dtype=object))[:3]] if hit.any() else []


def _series_units(df: pd.DataFrame, raw: pd.DataFrame, alive: pd.Series, unit_col: Optional[str],
                  cur_col: Optional[str]) -> Optional[Dict[str, Any]]:
    """Unité et devise par série (magasin, produit), telles qu'écrites dans le fichier ; `None` sans colonne.

    Valeur unique par série (une unité mêlée est bloquante plus haut) ; devise mêlée dans une série → `None`."""
    if unit_col is None and cur_col is None:
        return None
    from src.ingestion.quality.rules import units as r_unit
    keys = df.loc[alive, ["store_id", "product_id"]].astype(str)
    out = keys.drop_duplicates().set_index(["store_id", "product_id"])
    for name, col in (("unit", unit_col), ("currency", cur_col)):
        if col is None:
            out[name] = None
            continue
        shown = raw.loc[alive, col].astype("string").str.strip()
        norm = r_unit.values(raw.loc[alive, col])
        g = pd.DataFrame({"s": keys["store_id"], "p": keys["product_id"], "v": shown, "n": norm}).dropna(
            subset=["n"]).groupby(["s", "p"])
        first, distinct = g["v"].first(), g["n"].nunique()
        val = first.where(distinct == 1)
        out[name] = [None if pd.isna(x) else str(x) for x in val.reindex(out.index)]
    rows = [{"store_id": s, "product_id": p, "unit": r["unit"], "currency": r["currency"]}
            for (s, p), r in out.sort_index().iterrows()]
    return {"unit_column": unit_col, "currency_column": cur_col, "series": rows}


def normalize(raw: pd.DataFrame, mapping: Dict[str, Optional[str]],
              missing_days: Optional[str] = None, *, number_conventions: Optional[Dict[str, str]] = None,
              date_orders: Optional[Dict[str, str]] = None, decisions: Optional[Dict[str, str]] = None,
              context: Optional[Dict[str, Any]] = None, require_decisions: bool = True,
              series_first_sale: Optional[Dict[Tuple[str, str], str]] = None
              ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Historique quotidien canonique + rapport des transformations et rapport de qualité (M03-L04).

    `missing_days` : « unknown » par défaut (rien n'est inventé) ; « zero » reste possible, choisi
    explicitement ou conservé d'une configuration antérieure. `decisions` : {identifiant d'anomalie :
    option}, validées contre le rapport calculé ici ; une anomalie sans option par défaut attend une
    décision (`QualityDecisionRequired`, rien n'est publié). `number_conventions` / `date_orders` :
    réponses aux questions du profil de lecture (M03-L02). Chaque ligne reçue finit acceptée, en
    quarantaine ou exclue par une règle tracée (invariant vérifié). `series_first_sale` (M03-L07) :
    première vente de chaque série dans l'historique ACTIF ; un dépôt incrémental ne traite pas comme
    « avant la première vente » (ni « sans vente ») les zéros écrits d'une série déjà vendue."""
    from src.ingestion.quality import policy as qpolicy, report as qrep
    from src.ingestion.quality.quarantine import Quarantine
    from src.ingestion.quality.rules import (RULE_VERSION, duplicates as r_dup, identifiers as r_id,
                                             missing as r_miss, outliers as r_out, prices as r_price,
                                             returns as r_ret, temporal as r_time, units as r_unit)
    number_conventions = number_conventions or {}
    date_orders = date_orders or {}
    decisions = dict(decisions or {})
    context = context or {}
    missing_days = missing_days or "unknown"
    if missing_days not in ("zero", "unknown"):
        raise ValueError("missing_days doit valoir 'zero' ou 'unknown'")
    missing = [FIELDS[f][0] for f, (_, req, _) in FIELDS.items() if req and not mapping.get(f)]
    if missing:
        raise DataValidationError(f"Champs obligatoires non associés : {missing}")
    cols = [c for c in mapping.values() if c]
    for field_name in ("store_id", "product_id"):      # M03-L08 (ING-34)
        column = mapping.get(field_name)
        bad = _control_values(raw[column]) if column and column in raw.columns else []
        if bad:
            nul = any("\\x00" in b for b in bad)
            raise DataValidationError(
                f"La colonne « {column} » contient un caractère {'nul (octet 0)' if nul else 'de contrôle invisible'} "
                f"dans un identifiant (par exemple « {bad[0]} ») : deux codes différents pourraient être confondus. "
                "Corrigez ces cellules puis déposez le fichier à nouveau.")
    if len(set(cols)) != len(cols):
        raise DataValidationError("Une même colonne du fichier est associée à plusieurs champs.")
    for f, c in mapping.items():
        if c and c not in raw.columns:
            raise DataValidationError(f"Colonne {c!r} absente du fichier")

    rep = qrep.QualityReport(
        import_id=str(context.get("import_id") or ""), organization_id=context.get("organization_id"),
        workspace_id=context.get("workspace_id"), source_fingerprint=context.get("source_fingerprint"),
        mapping_fingerprint=context.get("mapping_fingerprint"), profile_version=context.get("profile_version"),
        policy_version=qpolicy.POLICY_VERSION, granularity="day")
    src_file = context.get("file")
    used: set = set()

    def ask(a: "qrep.Anomaly") -> Optional[str]:
        """Enregistre l'anomalie ; renvoie l'option retenue (décision validée, sinon option par défaut)."""
        rep.anomalies.append(a)
        if a.id in decisions:
            used.add(a.id)
            value = decisions[a.id]
            if a.blocking:
                raise qrep.QualityError(f"« {a.description} » est bloquant : aucune décision ne le lève")
            if value not in a.options:
                raise qrep.QualityError(f"décision « {value} » non admise pour {a.id} "
                                        f"(options : {', '.join(a.options)})")
            rep.decisions[a.id] = value
            return value
        return a.default

    def anomaly(rule_id: str, severity: str, nature: str, category: str, description: str, consequence: str,
                action: str, **kw) -> "qrep.Anomaly":
        return qrep.Anomaly(rule_id, severity, nature, category, description, consequence, action,
                            file=kw.pop("file", src_file), **kw)

    def trace(rule_id: str, justification: str, before: int, after: int, origin: str = "rule",
              decision_id: Optional[str] = None, **impact) -> None:
        rep.transformations.append(qrep.Transformation(rule_id, RULE_VERSION, justification, before, after,
                                                       impact, origin, decision_id))

    notes: List[str] = []
    raw = raw.reset_index(drop=True)
    n_in = len(raw)
    rows = pd.Series(np.arange(1, n_in + 1), index=raw.index)          # n° de ligne de données (1 = première)
    excluded: Dict[int, str] = {}
    quarantine = Quarantine()

    def exclude(mask: pd.Series, rule_id: str) -> int:
        new = [int(r) for r in rows[mask] if int(r) not in excluded and int(r) not in quarantine]
        for r in new:
            excluded[r] = rule_id
        return len(new)

    def alive() -> pd.Series:
        return ~rows.isin(list(excluded)) & ~rows.isin(quarantine.rows)

    used_cols = {c for c in mapping.values() if c}
    # M03-L05 : provenance d'une table assemblée (fichier, n° d'enregistrement) — jamais une donnée métier :
    # exclue des règles sur les colonnes annexes ; un doublon n'existe qu'au sein d'un même fichier source
    provenance = [c for c in PROVENANCE if c in raw.columns]
    other = [c for c in raw.columns if c not in used_cols and c not in provenance]

    # 1. Lignes brutes --------------------------------------------------------------------------------
    dup_view = raw.drop(columns=[c for c in provenance if c != "_source"])
    dup, line_col = r_dup.technical(dup_view, other, group="_source" if "_source" in raw.columns else None)
    if dup.any():
        a = anomaly("duplicates.technical", qrep.WARNING, qrep.TECHNICAL, "duplicates",
                    f"{clean._int(dup.sum())} ligne(s) en double à l'identique, même identifiant de ligne "
                    f"(« {line_col} ») : export répété.",
                    "Comptées deux fois, ces ventes doubleraient les quantités de leurs jours.",
                    "Les compter une seule fois.", rows=int(dup.sum()), column=line_col,
                    examples=tuple(raw.loc[dup, line_col].astype(str).head(5)), options=("exclude", "keep"),
                    default="exclude")
        if ask(a) == "exclude":
            n = exclude(dup, a.rule_id)
            notes.append(f"{clean._int(n)} ligne(s) en double à l'identique (même numéro de ligne, "
                         "export répété) comptée(s) une seule fois.")
            trace(a.rule_id, "même identifiant de ligne exporté deux fois", n_in, n_in - n,
                  decision_id=a.id, rows_excluded=n)
    elif r_dup.identical(dup_view):
        rep.anomalies.append(anomaly(
            "duplicates.identical_kept", qrep.INFO, qrep.BUSINESS, "duplicates",
            f"{clean._int(r_dup.identical(dup_view))} ligne(s) identique(s) à une autre, sans identifiant de ligne.",
            "Aucune : deux ventes identiques le même jour sont des ventes distinctes.",
            "Conservées.", rows=r_dup.identical(dup_view)))

    for c in other:
        if not any(w in clean._plain(c) for w in clean.STATUS_NAMES):
            continue
        st = raw[c].astype(str).map(clean._plain).str.strip()
        cancel = st.str.startswith(clean.CANCEL_WORDS) & alive()
        if cancel.any():
            shown = raw.loc[cancel, c].astype(str).str.strip().value_counts().index[:3]
            a = anomaly("returns.cancelled_lines", qrep.WARNING, qrep.BUSINESS, "returns",
                        f"{clean._int(cancel.sum())} ligne(s) de commandes annulées (colonne « {c} » : "
                        f"{', '.join('« ' + v + ' »' for v in shown)}).",
                        "Une commande annulée n'est pas une vente.", "Les écarter (annulations).",
                        rows=int(cancel.sum()), column=c, examples=tuple(shown), options=("exclude", "keep"),
                        default="exclude")
            if ask(a) == "exclude":
                n = exclude(cancel, a.rule_id)
                notes.append(f"{clean._int(n)} ligne(s) de commandes annulées écartée(s) "
                             f"(colonne « {c} » : {', '.join('« ' + v + ' »' for v in shown)}) : "
                             "ce ne sont pas des ventes.")
                trace(a.rule_id, "annulations", n_in, n_in - n, decision_id=a.id, rows_excluded=n)

    for c in other:                                      # ING-27 : « TEST » seulement là où il a un sens
        if raw[c].dtype != object:
            continue
        m = raw[c].astype(str).str.strip().str.match(clean.TEST_VALUE) & alive()
        if not m.any():
            continue
        meaningful = any(w in clean._plain(c) for w in TEST_COLUMN_WORDS)
        a = anomaly("lines.test_orders" if meaningful else "lines.test_value_elsewhere", qrep.WARNING,
                    qrep.BUSINESS, "structure",
                    f"{clean._int(m.sum())} ligne(s) marquée(s) « TEST » dans la colonne « {c} ».",
                    "Des commandes de test compteraient comme des ventes." if meaningful else
                    "Cette colonne ne décrit pas la commande : « TEST » peut y être une vraie valeur.",
                    "Les écarter." if meaningful else "Les garder, sauf décision contraire.",
                    rows=int(m.sum()), column=c, examples=tuple(raw.loc[m, c].astype(str).head(5)),
                    options=("exclude", "keep"), default="exclude" if meaningful else "keep")
        if ask(a) == "exclude":
            n = exclude(m, a.rule_id)
            notes.append(f"{clean._int(n)} ligne(s) de commandes de test écartée(s) (valeur « TEST » dans "
                         f"« {c} »).")
            trace(a.rule_id, "commandes de test", n_in, n_in - n, decision_id=a.id, rows_excluded=n)

    # 2. Identifiants (ING-01, ING-25) ----------------------------------------------------------------
    df = pd.DataFrame({f: raw[c] for f, c in mapping.items() if c}, index=raw.index)
    if "store_id" not in df:
        df["store_id"] = r_id.IMPLICIT_STORE
        rep.anomalies.append(anomaly(
            "identifiers.implicit_store", qrep.INFO, qrep.BUSINESS, "identifiers",
            "Pas de colonne magasin : un magasin unique implicite est supposé.",
            f"Toutes les ventes sont rattachées au magasin implicite « {r_id.IMPLICIT_STORE} », qui ne peut "
            "pas se confondre avec un vrai magasin.", "Aucune."))
        notes.append("Pas de colonne magasin : un magasin unique est supposé.")
    else:
        work = raw.copy()
        work[mapping["store_id"]] = r_id.raw_id(work[mapping["store_id"]])
        if work[mapping["store_id"]].isna().any():
            found, src = clean._recover_store(work, mapping["store_id"], other)
            if found:
                notes.append(f"{clean._int(found)} ligne(s) sans magasin : magasin retrouvé dans la colonne "
                             f"« {src} ».")
                rep.anomalies.append(anomaly(
                    "identifiers.store_recovered", qrep.INFO, qrep.BUSINESS, "identifiers",
                    f"{clean._int(found)} ligne(s) sans magasin, dont le code figure dans « {src} ».",
                    "Sans cela, ces lignes iraient en quarantaine.", "Magasin lu dans cette colonne.",
                    rows=found, column=mapping["store_id"]))
        df["store_id"] = work[mapping["store_id"]]
    for k, what in (("product_id", "produit"), ("store_id", "magasin")):
        df[k] = r_id.raw_id(df[k])
        col = mapping.get(k)
        if not col:
            continue
        reserved = (df[k] == r_id.IMPLICIT_STORE) & alive()
        if reserved.any():                               # ING-25 : identifiant réservé au magasin implicite
            quarantine.add(rows[reserved], "identifiers.reserved_value")
            rep.anomalies.append(anomaly(
                "identifiers.reserved_value", qrep.ERROR, qrep.TECHNICAL, "identifiers",
                f"{clean._int(reserved.sum())} ligne(s) dont le code {what} est « {r_id.IMPLICIT_STORE} », "
                "réservé au magasin implicite.", "Ce code ne peut pas désigner un vrai magasin ou produit.",
                "Quarantaine ; renommer ce code dans le fichier.", rows=int(reserved.sum()), column=col))
        blank = df[k].isna() & alive()
        if blank.any():
            quarantine.add(rows[blank], f"identifiers.missing_{k}")
            rep.anomalies.append(anomaly(
                f"identifiers.missing_{k}", qrep.ERROR, qrep.TECHNICAL, "identifiers",
                f"{clean._int(blank.sum())} ligne(s) sans {what}.",
                "Impossible de rattacher ces ventes à une série.", "Quarantaine.", rows=int(blank.sum()),
                column=col))
            if k == "store_id":
                notes.append(f"{int(blank.sum())} ligne(s) sans magasin (introuvable ailleurs dans le fichier) "
                             "mise(s) en quarantaine.")
        markers = r_id.na_markers(df.loc[alive(), k])
        if markers:
            rep.anomalies.append(anomaly(
                "identifiers.na_marker_kept", qrep.INFO, qrep.BUSINESS, "identifiers",
                f"Codes {what} qui ressemblent à une valeur manquante : "
                f"{', '.join('« ' + m + ' »' for m in markers[:5])}.",
                "Dans une colonne d'identifiants, ce sont des codes : ils sont gardés tels quels.",
                "Conservés comme identifiants.", column=col, examples=tuple(markers)))
        groups = r_id.candidate_groups(df.loc[alive(), k])
        if groups:
            shown = tuple(" = ".join(f"« {v} »" for v in g[:4]) for g in groups[:5])
            a = anomaly(f"identifiers.similar_{k}", qrep.WARNING, qrep.BUSINESS, "identifiers",
                        f"{clean._int(len(groups))} groupe(s) de codes {what} qui ne diffèrent que par la casse, "
                        "les accents, la ponctuation ou des zéros initiaux.",
                        "Gardés distincts : ce sont peut-être des articles différents (« 00123 » ≠ « 123 »).",
                        "Les réunir seulement si vous confirmez que ce sont les mêmes.", column=col,
                        rows=int(df.loc[alive(), k].isin([v for g in groups for v in g]).sum()),
                        examples=shown, needs_confirmation=True, options=("keep_distinct", "merge"),
                        default="keep_distinct")
            if ask(a) == "merge":
                canon = {v: g[0] for g in groups for v in g}
                changed = df[k].isin([v for v in canon if canon[v] != v])
                df.loc[changed, k] = df.loc[changed, k].map(canon)
                notes.append(f"{clean._int(changed.sum())} code(s) {what} écrit(s) autrement réunis, à votre "
                             f"demande : {', '.join(shown[:3])}.")
                trace(a.rule_id, "regroupement confirmé par l'utilisateur", int(changed.sum()),
                      int(changed.sum()), origin="user_decision", decision_id=a.id, groups=len(groups))

    # 3. Dates ----------------------------------------------------------------------------------------
    df["date"], fmt = _parse_dates(df["date"], date_orders.get(mapping["date"]))
    bad = df["date"].isna() & alive()
    if bad.any():
        if bad.sum() > UNREADABLE_DATES_BLOCKER * max(int(alive().sum()), 1):
            rep.anomalies.append(anomaly(
                "temporal.unreadable_dates", qrep.BLOCKER, qrep.TECHNICAL, "structure",
                f"{int(bad.sum())} dates illisibles sur {n_in} lignes.", "Colonne de dates mal choisie ou mal lue.",
                "Choisir la bonne colonne ou corriger le fichier.", rows=int(bad.sum()), column=mapping["date"]))
            raise DataValidationError(f"{int(bad.sum())} dates illisibles sur {n_in} lignes (format détecté : {fmt}).")
        quarantine.add(rows[bad], "temporal.unreadable_date")
        rep.anomalies.append(anomaly(
            "temporal.unreadable_date", qrep.ERROR, qrep.TECHNICAL, "temporal",
            f"{clean._int(bad.sum())} ligne(s) à date illisible.", "Impossible de placer ces ventes dans le temps.",
            "Quarantaine.", rows=int(bad.sum()), column=mapping["date"],
            examples=tuple(raw.loc[bad, mapping["date"]].astype(str).head(5))))
        notes.append(f"{clean._int(bad.sum())} ligne(s) à date illisible mise(s) en quarantaine.")
    notes.append(f"Format de date : {fmt}." if "," not in fmt else
                 f"Dates écrites en plusieurs formats, toutes lues : {fmt}.")

    # 4. Mesures --------------------------------------------------------------------------------------
    df["quantity"] = _numbers(df["quantity"], number_conventions.get(mapping["quantity"]), "quantité", notes)
    badq = df["quantity"].isna() & alive()
    if badq.any():
        quarantine.add(rows[badq], "missing.quantity_unreadable")
        rep.anomalies.append(anomaly(
            "missing.quantity_unreadable", qrep.ERROR, qrep.TECHNICAL, "missing",
            f"{clean._int(badq.sum())} quantité(s) vide(s) ou illisible(s).",
            "La quantité totale de ces jours est inconnue (jamais calculée sans ces lignes).",
            "Quarantaine ; la quantité de ces jours reste inconnue.", rows=int(badq.sum()), column=mapping["quantity"],
            examples=tuple(raw.loc[badq, mapping["quantity"]].astype(str).head(5))))
        notes.append(f"{clean._int(badq.sum())} quantité(s) vide(s) ou illisible(s) : lignes en quarantaine, "
                     "quantité de leur jour laissée inconnue.")
    invalid_day_rows = badq.copy()                       # lignes qui rendent leur jour invalide
    if "price" in df:
        df["price"] = _numbers(df["price"], number_conventions.get(mapping.get("price") or ""), "prix", notes)
        nonpos = (df["price"] <= 0) & alive()
        if nonpos.any():
            rep.anomalies.append(anomaly(
                "prices.non_positive", qrep.WARNING, qrep.BUSINESS, "prices",
                f"{clean._int(nonpos.sum())} prix nul(s) ou négatif(s).", "Pas un prix unitaire exploitable.",
                "Prix de ces lignes laissé inconnu (la vente est gardée).", rows=int(nonpos.sum()),
                column=mapping.get("price"), options=("unknown",), default="unknown"))
            df.loc[nonpos, "price"] = np.nan
            notes.append(f"{clean._int(nonpos.sum())} prix nul(s) ou négatif(s) considérés comme inconnus.")
            trace("prices.non_positive", "prix ≤ 0 non exploitable", int(nonpos.sum()), int(nonpos.sum()))
        wild = r_price.extreme(df["price"], df["product_id"]) & alive()
        if wild.any():
            a = anomaly("prices.extreme", qrep.WARNING, qrep.BUSINESS, "prices",
                        f"{clean._int(wild.sum())} prix démesuré(s) ou dérisoire(s) (plus de 20 fois la médiane "
                        "du produit, ou moins d'un vingtième).",
                        "Saisie en centimes ou erreur probable ; gardé tel quel sauf décision.",
                        "Le laisser inconnu si c'est une erreur.", rows=int(wild.sum()), column=mapping.get("price"),
                        examples=tuple(raw.loc[wild, mapping["price"]].astype(str).head(5)),
                        options=("keep", "unknown"), default="keep")
            if ask(a) == "unknown":
                df.loc[wild, "price"] = np.nan
                notes.append(f"{clean._int(wild.sum())} prix démesuré(s) laissé(s) inconnu(s), à votre demande.")
                trace(a.rule_id, "prix extrême déclaré erroné", int(wild.sum()), int(wild.sum()),
                      origin="user_decision", decision_id=a.id)
    # unités et devises : jamais converties, jamais additionnées entre elles ------------------------------
    unit_col = r_unit.find(raw, other, r_unit.UNIT_NAMES)
    if unit_col is not None:
        mixed = r_unit.mixed_series(df, raw[unit_col], ["store_id", "product_id"]) & alive()
        if mixed.any():
            shown = tuple(r_unit.distinct(raw.loc[mixed, unit_col])[:5])
            rep.anomalies.append(anomaly(
                "units.mixed", qrep.BLOCKER, qrep.BUSINESS, "units",
                f"Un même produit est vendu dans plusieurs unités (colonne « {unit_col} » : "
                f"{', '.join(shown)}).", "Additionner des unités différentes (kg et pièces…) n'a pas de sens.",
                "Exporter chaque produit dans une seule unité, ou en faire des produits distincts.",
                rows=int(mixed.sum()), column=unit_col, examples=shown))
            raise DataValidationError(
                f"Un même produit est vendu dans plusieurs unités (colonne « {unit_col} » : {', '.join(shown)}) : "
                "ces quantités ne peuvent pas être additionnées. Exportez chaque produit dans une seule unité.")
        several = r_unit.distinct(raw.loc[alive(), unit_col])
        if len(several) > 1:
            rep.anomalies.append(anomaly(
                "units.several", qrep.INFO, qrep.BUSINESS, "units",
                f"Plusieurs unités selon les produits (colonne « {unit_col} » : {', '.join(several[:5])}).",
                "Chaque série garde son unité ; rien n'est additionné entre séries.", "Aucune.",
                column=unit_col, examples=tuple(several[:5])))
    cur_col = r_unit.find(raw, other, r_unit.CURRENCY_NAMES)
    if cur_col is not None and "price" in df:
        mixed = r_unit.mixed_series(df, raw[cur_col], ["store_id", "product_id"]) & alive()
        if mixed.any():
            shown = tuple(r_unit.distinct(raw.loc[mixed, cur_col])[:5])
            a = anomaly("prices.mixed_currency", qrep.WARNING, qrep.BUSINESS, "prices",
                        f"Prix d'un même produit dans plusieurs devises (colonne « {cur_col} » : "
                        f"{', '.join(shown)}).", "Aucune conversion sans taux de change daté et sourcé : un prix "
                        "moyen mêlant deux devises serait faux.", "Prix de ces séries laissés inconnus (les "
                        "quantités sont gardées).", rows=int(mixed.sum()), column=cur_col, examples=shown,
                        options=("unknown",), default="unknown")
            ask(a)
            df.loc[mixed, "price"] = np.nan
            notes.append(f"{clean._int(mixed.sum())} ligne(s) au prix exprimé dans plusieurs devises pour un même "
                         "produit : prix laissés inconnus (aucune conversion).")
            trace(a.rule_id, "devises mêlées dans une série : aucune conversion", int(mixed.sum()),
                  int(mixed.sum()), decision_id=a.id)
        several = r_unit.distinct(raw.loc[alive(), cur_col])
        if len(several) > 1:
            rep.anomalies.append(anomaly(
                "prices.several_currencies", qrep.INFO, qrep.BUSINESS, "prices",
                f"Prix dans plusieurs devises selon les séries ({', '.join(several[:5])}).",
                "Jamais convertis ni comparés entre séries.", "Aucune.", column=cur_col,
                examples=tuple(several[:5])))
    # M04-L09 (ML-32) : unité et devise de chaque série publiées (labels.json, version), pour qu'aucun total ne
    # les additionne en aval ; devise mêlée dans une série = inconnue (prix déjà laissés inconnus ci-dessus)
    series_units = _series_units(df, raw, alive(), unit_col, cur_col if "price" in df else None)
    if "on_promo" in df:
        df["on_promo"], promo_notes = clean.to_promo(df["on_promo"], mapping.get("on_promo") or "")
        notes += promo_notes
    if "stock" in df:
        df["stock"] = _numbers(df["stock"], number_conventions.get(mapping.get("stock") or ""), "stock", notes)

    # 5. Temporalité et valeurs (ING-10, ING-07) ------------------------------------------------------
    iso = r_time.isolated_dates(df["date"].where(alive())) & alive()
    if iso.any():
        years = sorted({str(y) for y in df.loc[iso, "date"].dt.year.unique()})
        a = anomaly("temporal.isolated_dates", qrep.WARNING, qrep.BUSINESS, "temporal",
                    f"{clean._int(iso.sum())} ligne(s) datée(s) loin du reste de l'historique "
                    f"({', '.join(years[:4])}).",
                    "Vraies ventes (ouverture, essai) ou dates mal saisies : gardées tant que vous ne décidez pas.",
                    "Les écarter si ce sont des erreurs de saisie.", rows=int(iso.sum()), column=mapping["date"],
                    examples=tuple(raw.loc[iso, mapping["date"]].astype(str).head(5)), needs_confirmation=True,
                    options=("keep", "exclude"), default="keep")
        if ask(a) == "exclude":
            n = exclude(iso, a.rule_id)
            notes.append(f"{clean._int(n)} ligne(s) à date isolée écartée(s), à votre demande.")
            trace(a.rule_id, "dates isolées déclarées erronées", n_in, n_in - n, origin="user_decision",
                  decision_id=a.id, rows_excluded=n)

    keys = ["store_id", "product_id", "date"]
    live = df[alive()]
    target = r_ret.GROSS
    ret = r_ret.describe(live, keys)
    if ret["negative_lines"]:
        if r_ret.net_only(live, keys):
            a = anomaly("returns.net_only", qrep.WARNING, qrep.BUSINESS, "returns",
                        f"Une seule valeur par produit et par jour, dont {clean._int(ret['negative_lines'])} "
                        "négative(s) : le fichier donne des ventes NETTES (ventes moins retours).",
                        "Les ventes brutes ne peuvent pas être reconstruites ; un jour net négatif ne peut pas "
                        "servir de cible.", "Confirmer l'entraînement sur les ventes nettes (jours négatifs "
                        "laissés inconnus, jamais ramenés à zéro).", rows=ret["negative_lines"],
                        column=mapping["quantity"], needs_confirmation=True, options=("net",), default=None)
            if ask(a) == "net":
                target = r_ret.NET
        else:
            a = anomaly("returns.negative_lines", qrep.WARNING, qrep.BUSINESS, "returns",
                        f"{clean._int(ret['negative_lines'])} ligne(s) de quantité négative "
                        f"({clean._int(ret['units'])} unités) : retours, avoirs ou corrections.",
                        "Comptées à part : la demande prévue est celle des ventes brutes ; les lignes négatives "
                        "sont conservées dans « quantity_returned ».",
                        "Si ce sont des corrections de saisie du même jour, choisissez le net.",
                        rows=ret["negative_lines"], column=mapping["quantity"], options=("returns", "corrections"),
                        default="returns")
            if ask(a) == "corrections":
                target = r_ret.NET
            notes.append(f"{clean._int(ret['negative_lines'])} ligne(s) de quantité négative "
                         + ("comptées comme retours, à part des ventes (ventes brutes conservées)."
                            if target == r_ret.GROSS else "soustraites des ventes du jour (ventes nettes)."))

    typo = r_out.round_typos(df["quantity"].where(alive()), df["product_id"]) & alive()
    if typo.any():
        a = anomaly("outliers.round_quantity", qrep.WARNING, qrep.BUSINESS, "outliers",
                    f"{clean._int(typo.sum())} quantité(s) ronde(s) démesurée(s) (100, 200… pour un article vendu "
                    "d'habitude par quelques unités).", "Faute de frappe probable ; gardée sauf décision.",
                    "La laisser inconnue si c'est une erreur.", rows=int(typo.sum()), column=mapping["quantity"],
                    examples=tuple(raw.loc[typo, mapping["quantity"]].astype(str).head(5)),
                    options=("keep", "unknown"), default="keep")
        if ask(a) == "unknown":
            invalid_day_rows |= typo
            notes.append(f"{clean._int(typo.sum())} quantité(s) démesurée(s) : quantité de ces jours laissée "
                         "inconnue, à votre demande.")
            trace(a.rule_id, "quantité déclarée erronée", int(typo.sum()), int(typo.sum()),
                  origin="user_decision", decision_id=a.id)

    # 6. Première vente : rien n'est créé avant la première commercialisation connue ------------------
    ok = alive()
    pos = df["quantity"].where(ok & ~invalid_day_rows) > 0
    first = df[pos].groupby(["store_id", "product_id"])["date"].min().rename("_first")
    if series_first_sale:
        known = pd.Series(pd.to_datetime(list(series_first_sale.values())),
                          index=pd.MultiIndex.from_tuples(list(series_first_sale), names=["store_id", "product_id"]))
        first = pd.concat([first, known]).groupby(level=[0, 1]).min().rename("_first")
    lines = df.join(first, on=["store_id", "product_id"])
    never = ok & lines["_first"].isna()
    lead = ok & lines["_first"].notna() & (lines["date"] < lines["_first"])
    n_never = int(df[never].groupby(["store_id", "product_id"]).ngroups) if never.any() else 0
    if never.any():
        exclude(never, "series.no_sales")
        rep.anomalies.append(anomaly(
            "series.no_sales", qrep.INFO, qrep.BUSINESS, "temporal",
            f"{clean._int(n_never)} série(s) sans aucune vente.", "Rien à prévoir pour elles.",
            "Écartées (tracées).", rows=int(never.sum())))
        notes.append(f"{clean._int(n_never)} série(s) sans aucune vente écartée(s) (rien à prévoir).")
    if lead.any():
        exclude(lead, "series.before_first_sale")
        rep.anomalies.append(anomaly(
            "series.before_first_sale", qrep.INFO, qrep.BUSINESS, "temporal",
            f"{clean._int(lead.sum())} ligne(s) antérieure(s) à la première vente de leur série.",
            "Article pas encore référencé ou magasin pas encore ouvert : ce ne sont pas des ventes nulles.",
            "Ignorées (tracées).", rows=int(lead.sum())))
        notes.append(f"{clean._int(lead.sum())} ligne(s) antérieure(s) à la première vente de leur série ignorée(s) "
                     "(article pas encore référencé ou magasin pas encore ouvert).")
    ok = alive()
    if not ok.any() and not invalid_day_rows.any():
        raise DataValidationError("Aucune vente positive dans le fichier.")

    # 7. Agrégation au jour ---------------------------------------------------------------------------
    marks = (invalid_day_rows & df["date"].notna() & df["product_id"].notna() & df["store_id"].notna()
             & ~rows.isin(list(excluded)) & lines["_first"].notna() & (lines["date"] >= lines["_first"]))
    use = df[ok | marks].copy()                         # lignes publiées + lignes qui invalident leur jour
    use["_invalid"] = invalid_day_rows.reindex(use.index).fillna(False).astype(bool)
    q = use["quantity"]
    use["_sold"] = q.clip(lower=0) if target == r_ret.GROSS else q
    use["_ret"] = (-q.clip(upper=0)).where(q.notna())
    # sommes vectorisées ; un jour dont toutes les quantités sont illisibles reste NaN (équivalent de
    # sum(min_count=1), sans boucle Python par groupe)
    use["_sold_n"] = use["_sold"].notna()
    use["_ret_n"] = use["_ret"].notna()
    agg: Dict[str, Any] = {"_sold": "sum", "_ret": "sum", "_sold_n": "sum", "_ret_n": "sum",
                           "_invalid": "max", "_lines": "size"}
    use["_lines"] = 1
    if "price" in use:
        use["_rev"] = use["price"] * q.clip(lower=0)
        use["_qp"] = q.clip(lower=0).where(use["price"].notna())
        agg.update(_rev="sum", _qp="sum", price="mean")
    if "on_promo" in use:
        agg["on_promo"] = "max"
    if "stock" in use:
        agg["stock"] = "last"
    multi = int(use.duplicated(keys).sum())
    day = use.groupby(keys, sort=False).agg(agg).reset_index()
    day["_sold"] = day["_sold"].where(day.pop("_sold_n") > 0)
    day["_ret"] = day["_ret"].where(day.pop("_ret_n") > 0)
    if "price" in day:
        w = day["_rev"] / day["_qp"].replace(0, np.nan)
        day["price"] = w.fillna(day["price"])
        day = day.drop(columns=["_rev", "_qp"])
    if multi:
        notes.append(f"{clean._int(multi)} ligne(s) d'un même jour et produit agrégée(s) (quantités sommées).")
    day["quantity"] = day["_sold"]
    day.loc[day["_invalid"].astype(bool), "quantity"] = np.nan
    negative_net = day["quantity"] < 0
    if negative_net.any():                              # net négatif : cible invalide, jamais tronquée
        day.loc[negative_net, "_invalid"] = True
        day.loc[negative_net, "quantity"] = np.nan
        notes.append(f"{clean._int(negative_net.sum())} jour(s) au total net négatif : quantité laissée inconnue "
                     "(jamais ramenée à zéro).")
    has_returns = bool((day["_ret"].fillna(0) > 0).any()) and target == r_ret.GROSS
    if has_returns:
        day["quantity_returned"] = day["_ret"].fillna(0.0)
    day["_obs"] = True

    # 8. Fréquence ------------------------------------------------------------------------------------
    freq = detect_period(day["date"])
    if freq:
        raise DataValidationError(f"Les données semblent {freq} (toutes les dates tombent sur le même "
                                  "jour de la semaine ou du mois) : seul le quotidien est pris en charge pour "
                                  "l'instant. Si vous avez les ventes jour par jour, importez-les.")

    # 9. Calendrier : jours absents, fermetures (ING-08) ----------------------------------------------
    closed = []
    weekdays = r_time.closed_weekdays(day["date"])
    if weekdays:
        names = ", ".join(r_time.WEEKDAYS_FR[w] for w in weekdays)
        a = anomaly("temporal.closed_weekday", qrep.INFO, qrep.BUSINESS, "temporal",
                    f"Aucune vente n'est jamais enregistrée le {names}.",
                    "Fermeture hebdomadaire probable : ces jours ne sont pas des jours sans demande.",
                    f"Confirmer que le magasin est fermé le {names}.", needs_confirmation=True,
                    options=("unknown", "closed"), default="unknown", examples=(names,))
        if ask(a) == "closed":
            closed = weekdays
    end = day["date"].max()
    parts, added = [], 0
    for (store, prod), g in day.groupby(["store_id", "product_id"], sort=True):
        full = pd.date_range(g["date"].min(), end, freq="D")
        if len(full) != len(g):
            added += len(full) - len(g)
            g = g.set_index("date").reindex(full).rename_axis("date").reset_index()
            g["store_id"], g["product_id"] = store, prod
            g["_obs"] = g["_obs"].eq(True)
            if missing_days == "zero":
                g.loc[~g["_obs"], "quantity"] = 0.0
            if "quantity_returned" in g:
                g.loc[~g["_obs"], "quantity_returned"] = np.nan
            if "on_promo" in g:
                g["on_promo"] = g["on_promo"].fillna(0.0)
            if "stock" in g:
                g["stock"] = g["stock"].ffill()
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    df["_invalid"] = df["_invalid"].eq(True)
    if added:
        what = "comptés comme zéro vente" if missing_days == "zero" else "laissés inconnus"
        notes.append(f"{clean._int(added)} jour(s) absent(s) du fichier (entre la 1re vente de chaque série "
                     f"et la fin) {what}.")
        rep.anomalies.append(anomaly(
            "missing.absent_days", qrep.INFO if missing_days == "unknown" else qrep.WARNING, qrep.BUSINESS,
            "missing", f"{clean._int(added)} jour(s) absent(s) du fichier entre la première vente de chaque série "
            "et la fin.", "Laissés inconnus : rien n'est inventé." if missing_days == "unknown" else
            "Comptés comme zéro vente (configuration choisie) : statut « imputed ».",
            "Indiquer « zéro vente » seulement si l'export n'écrit que les jours vendus.", rows=0))

    # statut de chaque jour
    status = pd.Series(r_miss.UNKNOWN if missing_days == "unknown" else r_miss.IMPUTED, index=df.index,
                       dtype=object)
    status[df["_obs"] & (df["quantity"] > 0)] = r_miss.OBSERVED
    status[df["_obs"] & (df["quantity"] == 0)] = r_miss.EXPLICIT_ZERO
    if closed:
        c_mask = ~df["_obs"] & df["date"].dt.weekday.isin(closed)
        status[c_mask] = r_miss.CLOSED
        df.loc[c_mask, "quantity"] = np.nan
        trace("temporal.closed_weekday", "jours de fermeture confirmés", int(c_mask.sum()), int(c_mask.sum()),
              origin="user_decision")
    if "stock" in df:
        status[df["_obs"] & (df["stock"] <= 0)] = r_miss.STOCKOUT
    status[df["_invalid"]] = r_miss.INVALID
    df["day_status"] = status

    # prix : observé, reporté depuis le passé, jamais depuis le futur (ING-19)
    if "price" in df:
        observed = df["price"].notna() & df["_obs"]
        df = df.sort_values(["store_id", "product_id", "date"])
        df["price"] = df.groupby(["store_id", "product_id"])["price"].ffill()
        df["price_source"] = np.where(observed.reindex(df.index), r_price.OBSERVED,
                                      np.where(df["price"].notna(), r_price.CARRIED, r_price.UNKNOWN))
        before_first = int((df["price_source"] == r_price.UNKNOWN).sum())
        if before_first:
            rep.anomalies.append(anomaly(
                "prices.unknown_before_first", qrep.INFO, qrep.BUSINESS, "prices",
                f"{clean._int(before_first)} jour(s) sans prix connu (avant le premier prix observé de la série).",
                "Laissés sans prix : un prix futur ne remplit jamais le passé (fuite temporelle).", "Aucune.",
                rows=0))

    out_q = df.loc[df["_obs"] & ~df["_invalid"], "quantity"]
    robust = r_out.robust(df[df["_obs"] & ~df["_invalid"]], ["store_id", "product_id"])
    if robust.any():
        rep.anomalies.append(anomaly(
            "outliers.robust", qrep.INFO, qrep.BUSINESS, "outliers",
            f"{clean._int(robust.sum())} jour(s) aux ventes très au-dessus de l'habitude de leur série "
            "(médiane + 10 MAD et Q3 + 3 IQR).", "Gardés tels quels : pic réel (promotion, événement) ou erreur.",
            "Vérifier ; aucune suppression ni écrêtage automatique.", rows=int(robust.sum())))
    spans = r_time.series_spans(df[df["_obs"] & ~df["_invalid"]], ["store_id", "product_id"])
    if spans["launched"] or spans["stopped"]:
        rep.anomalies.append(anomaly(
            "temporal.launch_stop", qrep.INFO, qrep.BUSINESS, "temporal",
            f"{clean._int(spans['launched'])} série(s) lancée(s) en cours d'historique, "
            f"{clean._int(spans['stopped'])} sans vente sur les 28 derniers jours.",
            "Aucun jour n'est créé avant la première vente ; un arrêt n'est pas une baisse de demande.",
            "Aucune.", rows=0))

    # 10. Quarantaine : jamais d'import partiel implicite ---------------------------------------------
    if len(quarantine):
        share = f"{100 * len(quarantine) / max(n_in, 1):.1f}".replace(".", ",")      # « 0,2 % »
        ask(anomaly("quarantine.rows", qrep.ERROR, qrep.TECHNICAL, "structure",
                    f"{clean._int(len(quarantine))} ligne(s) sur {clean._int(n_in)} en quarantaine ({share} %).",
                    "Ces lignes ne seront pas importées ; quand on peut les situer, la quantité de leur jour reste "
                    "inconnue.", "Consulter la quarantaine, corriger le fichier, ou confirmer leur exclusion.",
                    rows=len(quarantine), needs_confirmation=True, options=("exclude",)))

    # 11. Vérifications : comptes et conservation -----------------------------------------------------
    accepted = int(ok.sum())
    rep.counts = qrep.Counts(received=n_in, accepted=accepted, quarantined=len(quarantine),
                             excluded=len(excluded))
    rep.counts.check()
    # conservation : la somme des lignes acceptées des jours valides = la somme publiée de ces jours
    valid_keys = day.loc[~day["_invalid"].astype(bool)].set_index(keys).index
    src_sold = use.loc[use.set_index(keys).index.isin(valid_keys), "_sold"]
    valid_days = df["_obs"] & ~df["_invalid"]
    expected, published = float(src_sold.sum()), float(df.loc[valid_days, "quantity"].sum())
    if abs(expected - published) > 1e-6 * max(1.0, abs(expected)):
        raise qrep.QualityError(f"conservation des quantités violée : {expected} lues ≠ {published} publiées")
    unknown_keys = set(decisions) - used
    if unknown_keys:
        raise qrep.QualityError(f"décision inconnue : {sorted(unknown_keys)[0]} (le rapport a changé : relisez-le)")

    df = df.drop(columns=["_sold", "_ret", "_invalid", "_lines", "_obs"], errors="ignore")
    order = ["date", "store_id", "product_id", "quantity", "quantity_returned", "price", "price_source",
             "on_promo", "stock", "day_status"]
    df = df[[c for c in order if c in df.columns]].sort_values(["store_id", "product_id", "date"])
    rep.products, rep.stores = int(df["product_id"].nunique()), int(df["store_id"].nunique())
    rep.period = (str(df["date"].min().date()), str(end.date()))
    rep.day_status = {k: int(v) for k, v in df["day_status"].value_counts().sort_index().items()}
    rep.before_after = {
        "rows": {"before": n_in, "after": accepted},
        "quantity": {"before": float(src_sold.sum()), "after": float(out_q.sum())},
    }
    stats = {
        "rows_in": n_in, "rows_out": len(df),
        "n_series": int(df.groupby(["store_id", "product_id"]).ngroups),
        "n_stores": int(df["store_id"].nunique()), "n_products": int(df["product_id"].nunique()),
        "start": str(df["date"].min().date()), "end": str(end.date()),
        "days": int((end - df["date"].min()).days) + 1,
        "zero_share": round(float((df["quantity"] == 0).mean()), 4),
        "stockout_days": int((df["stock"] <= 0).sum()) if "stock" in df else None,
        "target": "quantity_sold" if target == r_ret.GROSS else "quantity_net",
        "rows_quarantined": len(quarantine), "rows_excluded": len(excluded),
    }
    doc = rep.to_document()
    result = {"notes": notes, "stats": stats, "data_quality": doc, "series_units": series_units,
              "_quarantine": (quarantine, raw.assign(_row=rows.to_numpy()))}
    if require_decisions and not rep.publishable:
        pend = [a for a in rep.anomalies if a.id in doc["pending"]]
        raise QualityDecisionRequired(
            "Votre fichier demande une décision avant l'import : "
            + " ".join(f"{a.description} {a.action}" for a in pend), {**doc, "notes": notes})
    return df.reset_index(drop=True), result


# ---------------------------------------------------------------------------
PROFILES = [
    # (historique minimal en jours, nom, jours de validation, jours de test, ajustements de config)
    (730, "long (≥ 2 ans)", 91, 91, {}),
    (365, "moyen (1 à 2 ans)", 56, 56, {}),
    (MIN_DAYS, "court (< 1 an)", 28, 28,
     {"features": {"lags": [7, 14], "windows": [7]}, "validation": {"inner_holdout_days": 14}}),
]


def plan_splits(start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, Any]:
    days = int((end - start).days) + 1
    if days < MIN_DAYS:
        raise DataValidationError(f"Historique de {days} jours : il en faut au moins {MIN_DAYS} (20 semaines) "
                                  "pour entraîner, valider et tester honnêtement.")
    for min_days, name, v, t, overrides in PROFILES:
        if days >= min_days:
            break
    test_start = end - pd.Timedelta(days=t - 1)
    val_start = test_start - pd.Timedelta(days=v)
    d = lambda x: str(pd.Timestamp(x).date())  # noqa: E731
    return {"profile": name, "days": days, "overrides": overrides,
            "train": [d(start), d(val_start - pd.Timedelta(days=1))],
            "validation": [d(val_start), d(test_start - pd.Timedelta(days=1))],
            "test": [d(test_start), d(end)]}


def _merge(base: Dict, over: Dict) -> Dict:
    for k, v in over.items():
        base[k] = _merge(dict(base.get(k) or {}), v) if isinstance(v, dict) else v
    return base


def config_revision() -> int:
    from src.workspace.config_migrations import CONFIG_REVISION
    return CONFIG_REVISION


def build_config(ws: Workspace, columns: List[str], plan: Dict[str, Any], holidays: str) -> Dict[str, Any]:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["schema_version"] = 1
    raw["config_revision"] = config_revision()
    raw["path_base"] = "workspace"
    raw["data"] = {
        "original_dir": "data/original",
        "sources_dir": "data/sources",
        "files": {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"},
        "date_col": "date", "series_cols": ["store_id", "product_id"], "target": "quantity",
        "known_future": [c for c in ("price", "on_promo") if c in columns],
        # prix tiré des ventes (ticket moyen du jour) : il ne change que les jours de vente, sa valeur
        # future n'est pas connue → dernière valeur connue, au backtest comme en production
        "carried_forward": ["price"] if "price" in columns else [],
        "stock_col": "stock" if "stock" in columns else None,
        "excluded_series": [],
    }
    raw["features"]["calendar_events"] = holidays != "none"
    if holidays != "none":
        raw["features"]["holiday_country"] = holidays
    raw["paths"] = {"runs_dir": "runs", "reports_dir": "reports"}
    return _merge(raw, plan["overrides"])


IMPORT_MODES = ("auto", "append", "correction", "replace")


class ImportDecisionRequired(DataValidationError):
    """Le dépôt ne peut pas être publié sans une décision explicite de l'utilisateur (M03-L07) : ventes déjà
    importées qui diffèrent (correction ou remplacement), confirmation d'un mode qui remplace des ventes,
    politique des jours absents changée. Rien n'est publié. `payload` : delta lisible, modes possibles,
    portée proposée, jeton du plan (à renvoyer avec la décision)."""

    def __init__(self, code: str, message: str, payload: Dict[str, Any]):
        super().__init__(message)
        self.code = code
        self.payload = payload


def _merge_units(ws: Workspace, df: pd.DataFrame, deposit: Optional[Dict[str, Any]],
                 keep_parent: bool) -> Optional[Dict[str, Any]]:
    """M04-L09 (ML-32) : unités des séries de la version publiée. Ajout ou correction : celles de la version
    active pour les séries absentes du dépôt ; une série dont l'unité change d'un import à l'autre devient
    inconnue (jamais d'unité choisie d'office). Remplacement : celles du dépôt seulement."""
    parent: Dict[Tuple[str, str], Dict[str, Any]] = {}
    meta: Dict[str, Any] = {}
    if keep_parent:
        try:
            old = (json.loads((ws.path / "labels.json").read_text(encoding="utf-8")) or {}).get("units")
        except (OSError, ValueError):
            old = None
        if old:
            meta = {k: old.get(k) for k in ("unit_column", "currency_column")}
            parent = {(r["store_id"], r["product_id"]): r for r in old.get("series", [])}
    if deposit is None and not parent:
        return None
    new = {(r["store_id"], r["product_id"]): r for r in (deposit or {}).get("series", [])}
    if deposit:
        meta = {k: deposit.get(k) or meta.get(k) for k in ("unit_column", "currency_column")}
    rows = []
    for s, p in df[["store_id", "product_id"]].astype(str).drop_duplicates().itertuples(index=False):
        a, b = parent.get((s, p)), new.get((s, p))
        r = {"store_id": s, "product_id": p, "unit": None, "currency": None}
        for k in ("unit", "currency"):
            va, vb = (a or {}).get(k), (b or {}).get(k)
            if va and vb and va.casefold() != vb.casefold():
                r[k] = None                          # unité changée entre deux imports : inconnue
            else:
                r[k] = vb or va
        rows.append(r)
    return {**meta, "series": sorted(rows, key=lambda r: (r["store_id"], r["product_id"]))}


def _active_table(ws: Workspace) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame], Dict[str, Any]]:
    """(pointeur, table normalisée de la version active, choix d'import de cette version). Empreintes
    vérifiées à la lecture ; version illisible : erreur, jamais « pas de données »."""
    from src.ingestion import delta
    current = versions.read_current(ws.path)
    if current is None:
        return None, None, {}
    vid = current["dataset_version_id"]
    manifest = versions.load_manifest(ws.path, vid)
    parent = delta.read_sales_csv(versions.read_version_file(ws.path, vid, "sales_daily.csv.gz", manifest))
    inputs = (manifest.get("identity") or {}).get("inputs") or {}
    choices = dict(inputs.get("import_choices") or {})
    return current, parent, {"missing_days": choices.get("missing_days"), "holidays": choices.get("holidays")}


def _recorded_fingerprint(ws: Workspace, current: Optional[Dict[str, Any]]) -> Optional[str]:
    """Empreinte `canonical_fingerprint` de la table active, telle que Horizon l'a enregistrée à la
    publication — uniquement si le manifeste est bien celui du pointeur (empreinte du manifeste) et si son
    identité recalculée redonne l'identifiant de la version (adressage par contenu). Sinon None : rien n'est
    supposé, la comparaison complète a lieu (M03-L08, réimport identique)."""
    if current is None:
        return None
    vid = current["dataset_version_id"]
    try:
        if versions.manifest_sha(ws.path, vid) != current.get("manifest_sha256"):
            return None
        manifest = versions.load_manifest(ws.path, vid)
    except (versions.VersionError, OSError):
        return None
    ident = manifest.get("identity") or {}
    inputs = ident.get("inputs") or {}
    if versions.sha256_bytes(versions.canonical_json(inputs)) != ident.get("sha256") \
            or "dsv-" + str(ident.get("sha256"))[:24] != vid:
        return None
    fp = (inputs.get("data") or {}).get("fingerprint")
    return fp if isinstance(fp, str) and fp else None


def _first_sales(parent: Optional[pd.DataFrame]) -> Dict[Tuple[str, str], str]:
    """Première vente (quantité > 0) de chaque série de la version active."""
    if parent is None or not len(parent):
        return {}
    sold = parent[pd.to_numeric(parent["quantity"], errors="coerce") > 0]
    first = sold.groupby(["store_id", "product_id"])["date"].min()
    return {(str(s), str(p)): str(d) for (s, p), d in first.items()}


def _settings_state(ws: Workspace) -> Tuple[Dict[str, Any], str]:
    """Réglages de l'utilisateur (lecture stricte) complétés des choix de modèles faits directement dans
    `pipeline.yaml` (capturés, jamais perdus), et empreinte de leur révision (pour le plan)."""
    from src.workspace import config_migrations
    values = user_settings.read(ws.path)
    if ws.config_path.exists():
        captured = config_migrations.capture_overrides(config_migrations.read_strict(ws.config_path))
        values[user_settings.MODEL] = config_migrations.merge_overrides(values.get(user_settings.MODEL) or {},
                                                                        captured)
    # le calendrier n'entre dans l'empreinte que s'il est déclaré : révision des espaces antérieurs inchangée
    revision = versions.sha256_bytes(versions.canonical_json(
        {k: values.get(k) for k in (*user_settings.FIELDS, user_settings.MODEL,
                                    *((user_settings.CALENDAR,) if values.get(user_settings.CALENDAR) else ()))}))
    return values, revision


def plan_token(*, organization_id: Optional[str], workspace: str, current: Optional[Dict[str, Any]],
               settings_revision: str, deposit_sha256: str, mapping_fingerprint: Optional[str],
               quality_fingerprint: Optional[str], choices: Dict[str, Any]) -> str:
    """Jeton du plan d'import : lie la décision de l'utilisateur à ce qu'il a vu (organisation, espace,
    version de départ et son événement, réglages, ventes du dépôt, correspondance des colonnes, décisions de
    qualité, choix d'import). Recalculé sous le verrou à la publication : tout écart → `plan_stale`."""
    doc = {"organization_id": organization_id or None, "workspace": workspace,
           "base_version": current and current["dataset_version_id"], "base_event": current and current["event_id"],
           "settings": settings_revision, "deposit": deposit_sha256, "mapping": mapping_fingerprint,
           "quality": quality_fingerprint, "choices": choices}
    return versions.sha256_bytes(versions.canonical_json(doc))[:40]


def _deposit_seen(ws: Workspace, deposit_sha256: str) -> Optional[Dict[str, Any]]:
    """Import publié antérieur dont le dépôt avait EXACTEMENT ces ventes (identité métier du dépôt)."""
    root = ws.path / versions.IMPORTS_DIR
    if not root.is_dir():
        return None
    found = None
    for d in sorted(root.iterdir()):
        try:
            doc = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if doc.get("deposit_facts_sha256") == deposit_sha256 and doc.get("outcome") in ("published", "initial"):
            found = {"import_id": doc.get("import_id"), "created_at": doc.get("created_at"),
                     "mode": doc.get("mode"), "dataset_version_id": doc.get("dataset_version_id")}
    return found


def _month_label(m: str) -> str:
    names = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]
    return f"{names[int(m[5:7]) - 1]} {m[:4]}"


def _months_text(months: List[str]) -> str:
    if not months:
        return ""
    return _month_label(months[0]) if len(months) == 1 else f"{_month_label(months[0])} à {_month_label(months[-1])}"


def ingest(ws: Workspace, raw: pd.DataFrame, mapping: Dict[str, Optional[str]], *,
           missing_days: Optional[str] = None, holidays: Optional[str] = None,
           upload_name: str = "ventes.csv", upload_bytes: Optional[bytes] = None,
           upload_path: Optional[Path] = None, number_conventions: Optional[Dict[str, str]] = None,
           date_orders: Optional[Dict[str, str]] = None,
           reading: Optional[Dict[str, Any]] = None,
           mapping_spec: Optional[Dict[str, Any]] = None,
           decisions: Optional[Dict[str, str]] = None,
           context: Optional[Dict[str, Any]] = None,
           assembly: Optional[Dict[str, Any]] = None,
           assembly_set_aside: Optional[Path] = None,
           raw_sources: Optional[List[Dict[str, Any]]] = None,
           logical_sources: Optional[List[Dict[str, Any]]] = None,
           sources_meta: Optional[Dict[str, Any]] = None,
           storage_check=None,
           audit: Optional[Dict[str, Any]] = None,
           mode: str = "auto",
           correction: Optional[Dict[str, Any]] = None,
           confirm: bool = False,
           plan: Optional[str] = None,
           identity_links: Optional[Dict[str, Any]] = None,
           keep_absent_settings: bool = False,
           dry_run: bool = False) -> Dict[str, Any]:
    """Importe un dépôt de ventes dans l'espace et prépare l'entraînement (sans le lancer).

    `assembly` : rapport d'un assemblage multi-fichiers VÉRIFIÉ (plan, conflits, rattachements, bilan de
    conservation, libellés) et `assembly_set_aside` : ses lignes mises de côté par décision (M03-L05) ; publiés
    dans la même transaction (`assembly.json`, `assembly_set_aside.csv`, `labels.json`).

    `reading` : profil de lecture de la source (M03-L02). `mapping_spec` : correspondance validée (M03-L03).
    `missing_days` / `holidays` : None = choix déjà retenus pour l'espace (un réimport ne les remet jamais aux
    valeurs par défaut), sinon « unknown » / « FR ». `decisions` : décisions de qualité (M03-L04).

    M03-L06 : la même transaction publie les octets exacts des sources, le manifeste de l'import, la version de
    données immuable, les réglages de l'utilisateur et le pointeur de version active. `audit` : {"actor",
    "organization_id", "upload_id"} (hors identité de la version).

    M03-L07 — modes (le dépôt est comparé, jour par jour, à la version active ; `src/ingestion/delta.py`) :
    - `auto` (défaut) : premier import → publié ; mêmes ventes → AUCUNE nouvelle version (`outcome`
      « unchanged ») ; seulement des ventes nouvelles → ajout ; ventes déjà importées qui diffèrent →
      `ImportDecisionRequired` (correction ou remplacement à choisir), sauf si ce dépôt exact a déjà été importé
      (`outcome` « already_imported » : rien ne change, une correction postérieure n'est jamais annulée) ;
    - `append` : ajout seulement (refusé si des ventes déjà importées diffèrent) ;
    - `correction` (avec `confirm=True`) : remplace la portée `correction` = {start, end, stores,
      series_scope} (par défaut : période, magasins et séries du fichier) ; rien d'autre ne change ;
    - `replace` (avec `confirm=True`) : le dépôt devient le jeu actif ; l'ancienne version reste restaurable.
    `plan` : jeton reçu avec la demande de décision ; s'il ne correspond plus (version active, réglages, dépôt,
    correspondance, décisions ou choix changés depuis), la publication est refusée (`plan_stale`).
    `identity_links` : correspondances d'identifiants CONFIRMÉES ({"stores": {ancien: nouveau}, "products": …}) ;
    `keep_absent_settings` : garder en attente les réglages des séries absentes.

    M03-L09 — `dry_run=True` : MÊME calcul, sous le même verrou, jusqu'au choix du mode et au delta appliqué, puis
    arrêt AVANT toute préparation ou publication.
    - Rendu : `outcome="preview"`, avec ce que la publication ferait (`would`, `mode`, `applied`), le delta, le
      rapport de qualité du dépôt et le jeton `plan`. La publication doit présenter ce jeton : tout changement
      depuis l'aperçu la refuse (`plan_stale`).
    - Écritures : aucune, sauf l'initialisation « historique » d'un espace antérieur à L06, que la publication
      ferait à l'identique.
    - Les décisions encore nécessaires sont levées comme pour un import réel."""
    from src.ingestion import delta as dmod
    from src.ingestion.ids import canonical_fingerprint
    from src.ingestion.quality import policy as qpolicy
    from src.features.calendar import supported_countries
    if mode not in IMPORT_MODES:
        raise DataValidationError(f"Mode d'import inconnu : {mode}")
    if holidays is None:
        holidays = ws.meta.get("holidays") or "FR"
    if holidays != "none" and holidays not in supported_countries():
        raise DataValidationError(f"Pays inconnu pour les jours fériés : {holidays}")
    if missing_days is None:
        missing_days = ws.meta.get("missing_days") or "unknown"
    from src.ingestion.ids import new_import_id
    import_id = str((context or {}).get("import_id") or new_import_id())
    audit = dict(audit or {})
    ctx = {"workspace_id": ws.slug, "file": upload_name, "import_id": import_id,
           "mapping_fingerprint": (mapping_spec or {}).get("fingerprint"),
           "source_fingerprint": ((reading or {}).get("source") or {}).get("sha256"),
           "profile_version": (reading or {}).get("profile_version"), **(context or {})}
    if versions.read_current(ws.path) is None and (ws.path / "data" / "sources" / "checksums.json").is_file():
        # M03-L06 : espace antérieur au versionnement. Ses données actuelles deviennent d'abord une version
        # « historique » (dérivée des CSV normalisés), pour rester restaurables après ce nouvel import.
        initialize_historical(ws, actor=audit.get("actor") or "system")
    # M03-L07 (D63) : la normalisation d'un dépôt incrémental connaît la première vente de chaque série
    # active (lue avant le verrou, revérifiée sous le verrou : si elle a changé, `plan_stale`). Un
    # remplacement n'en tient pas compte : le fichier devient l'historique.
    first_sales: Dict[Tuple[str, str], str] = {}
    if mode != "replace":
        _, seen_parent, _ = _active_table(ws)
        first_sales = _first_sales(seen_parent)
        del seen_parent
    deposit, report = normalize(raw, mapping, missing_days, number_conventions=number_conventions,
                                date_orders=date_orders, decisions=decisions, context=ctx,
                                series_first_sale=first_sales or None)
    quarantine, raw_rows = report.pop("_quarantine")
    deposit_units = report.pop("series_units", None)
    policy = qpolicy.QualityPolicy(
        decisions=dict(report["data_quality"]["decisions"]), missing_days=missing_days,
        source_fingerprint=ctx.get("source_fingerprint"), mapping_fingerprint=ctx.get("mapping_fingerprint"),
        conventions_fingerprint=qpolicy.conventions_fingerprint(number_conventions, date_orders))
    deposit_sha = canonical_fingerprint(deposit)
    upload_relative = Path("upload") / re.sub(r"[^\w.\-]", "_", upload_name)
    labels = (assembly or {}).get("labels") or {"products": {}, "stores": {}}
    choices = {"missing_days": missing_days, "holidays": holidays}
    mapping_fp = (mapping_spec or {}).get("fingerprint") or versions.sha256_bytes(versions.canonical_json(mapping))
    assembly_doc = _assembly_document(assembly)

    # ING-05 : tout le nouvel état est préparé dans un mini-espace isolé, validé, puis publié en une
    # transaction journalisée (src/workspace/publish.py). M03-L07 : la version de départ, les réglages et le
    # delta sont lus SOUS le verrou de publication : ce qui est publié est calculé sur l'état réellement actif.
    with ImportTransaction(ws.path) as tx:
        current, parent, parent_choices = _active_table(ws)
        if mode != "replace" and _first_sales(parent) != first_sales:
            raise versions.VersionError("plan_stale", "Vos données ont changé pendant la préparation de cet "
                                        "import : relancez-le pour le comparer à vos ventes actuelles.")
        values, settings_revision = _settings_state(ws)
        token = plan_token(organization_id=audit.get("organization_id"), workspace=ws.slug, current=current,
                           settings_revision=settings_revision, deposit_sha256=deposit_sha,
                           mapping_fingerprint=mapping_fp, quality_fingerprint=policy.fingerprint, choices=choices)
        if plan is not None and plan != token:
            raise versions.VersionError("plan_stale", "Les données ou les réglages de l'espace ont changé depuis "
                                        "l'aperçu de cet import : relisez l'aperçu et confirmez à nouveau.")
        # M03-L08 : dépôt identique à la version active (empreinte RECALCULÉE du dépôt = empreinte enregistrée
        # par Horizon dans le manifeste vérifié de cette version) : les empreintes série × mois sont inutiles.
        dl = dmod.compare(parent, deposit,
                          identical=parent is not None and _recorded_fingerprint(ws, current) == deposit_sha)
        fp_cache: Dict[str, Any] = {}            # empreintes série × mois calculées une seule fois (M03-L08)
        summary = dmod.summary(dl, labels=labels)
        scope = dmod.parse_scope(correction, deposit) if parent is not None else None
        changed_months = [m["month"] for m in summary["months"] if m["status"] == "corrected"]
        payload = {"delta": summary, "plan": token, "proposed_scope": scope and scope.to_dict(),
                   "active_version": current and current["dataset_version_id"]}

        def decision(code: str, message: str, allowed: List[str]) -> ImportDecisionRequired:
            return ImportDecisionRequired(code, message, {**payload, "allowed_modes": allowed})

        if parent is None:
            chosen, outcome = "replace", "initial"
        else:
            policy_changed = parent_choices.get("missing_days") not in (None, missing_days)
            if mode == "auto":
                if policy_changed:
                    raise decision("policy_changed", "Vous avez changé la façon de compter les jours absents : "
                                   "toutes vos ventes doivent être relues. Seul un remplacement complet, confirmé, "
                                   "le permet.", ["replace"])
                seen = _deposit_seen(ws, deposit_sha) if dl.proposal == "decision" else None
                if dl.proposal == "unchanged" and parent_choices == choices:
                    chosen, outcome = None, "unchanged"
                elif dl.proposal in ("unchanged", "append"):
                    chosen, outcome = "append", "published"
                elif seen is not None:
                    chosen, outcome = None, "already_imported"
                    payload["seen"] = seen
                elif dl.proposal == "identify":
                    raise decision("series_unrelated",
                                   "Aucun des magasins/produits de ce fichier n'existe dans vos ventes actuelles, "
                                   "sur une période qui les recouvre : s'agit-il de nouveaux magasins ou produits à "
                                   "ajouter, ou de codes renommés (le fichier remplace alors votre historique) ?",
                                   ["append", "replace"])
                else:
                    raise decision("import_mode_required",
                                   f"Ce fichier contient des ventes déjà importées qui diffèrent "
                                   f"({_months_text(changed_months)}) : dites-nous s'il corrige ces ventes ou "
                                   "s'il remplace tout votre historique.", ["correction", "replace"])
            else:
                if mode in ("correction", "replace") and not confirm:
                    raise decision("import_confirmation_required", "Ce mode remplace des ventes déjà importées : "
                                   "confirmez-le après avoir relu l'aperçu.", [mode])
                if policy_changed and mode != "replace":
                    raise decision("policy_changed", "Vous avez changé la façon de compter les jours absents : "
                                   "seul un remplacement complet, confirmé, le permet.", ["replace"])
                chosen, outcome = mode, "published"
        if chosen is not None:
            try:
                df, stats = dmod.apply(parent, deposit, chosen, missing_days=missing_days, scope=scope, delta=dl,
                                       fingerprints=fp_cache)
            except dmod.DeltaError as exc:
                raise ImportDecisionRequired(exc.code, str(exc), {**payload, **exc.details,
                                                                  "allowed_modes": ["correction", "replace"]}) \
                    from exc
            if parent is not None and parent_choices == choices \
                    and canonical_fingerprint(df) == canonical_fingerprint(parent):
                chosen, outcome = None, "unchanged"            # ex. correction qui redonne les mêmes ventes
        if dry_run:
            if chosen is not None and len(df):
                # Même refus que la publication (historique trop court…) : l'aperçu ne promet rien d'impubliable.
                plan_splits(pd.Timestamp(df["date"].min()), pd.Timestamp(df["date"].max()))
            applied = stats if chosen is not None else None
            return {"outcome": "preview", "would": outcome, "mode": chosen, "mode_requested": mode,
                    "delta": summary, "plan": token, "proposed_scope": payload["proposed_scope"],
                    "active_version": payload["active_version"], "seen": payload.get("seen"),
                    "applied": applied, "rows": int(len(df)) if chosen is not None else None,
                    "period": ([str(pd.Timestamp(df["date"].min()).date()), str(pd.Timestamp(df["date"].max()).date())]
                               if chosen is not None and len(df) else None),
                    "data_quality": report["data_quality"], "quarantine": quarantine.summary(len(raw_rows)),
                    "stats": report["stats"], "notes": list(report["notes"]), "import_id": import_id,
                    "choices": choices}
        if chosen is None:
            event = {"type": "reimport_" + outcome, "import_id": import_id, "event_id": uuid.uuid4().hex,
                     "dataset_version_id": current["dataset_version_id"], "deposit_facts_sha256": deposit_sha,
                     "mode_requested": mode, "activated_at": versions._now(), "actor": audit.get("actor", ""),
                     "file": upload_name, "seen_import": (payload.get("seen") or {}).get("import_id")}
            versions.append_audit(ws.path, event)
            message = ("Ces ventes sont déjà dans Horizon : rien n'a changé (aucune nouvelle version)."
                       if outcome == "unchanged" else
                       f"Ce fichier a déjà été importé{_on_date((payload.get('seen') or {}).get('created_at'))}. "
                       f"Vos ventes ont été corrigées depuis ({_months_text(changed_months)}) : la correction est "
                       "conservée, rien n'a changé.")
            return {"outcome": outcome, "mode": None, "message": message, "delta": summary, "plan": token,
                    "dataset_version_id": current["dataset_version_id"], "version_reused": True,
                    "import_id": import_id, "notes": [message], "stats": report["stats"],
                    "plan_splits": None}

        plan_doc = plan_splits(pd.Timestamp(df["date"].min()), pd.Timestamp(df["date"].max()))
        carried, carried_notes = settings_guard.carry_over(ws, df, labels, identity_links=identity_links,
                                                           keep_absent=keep_absent_settings)
        carried[user_settings.MODEL] = values.get(user_settings.MODEL) or {}
        carried[user_settings.CALENDAR] = values.get(user_settings.CALENDAR)    # ML-55 : calendrier déclaré conservé
        notes = list(report["notes"]) + carried_notes + _mode_notes(chosen, stats, summary)
        stats_doc = _stats(df, report["stats"])

        stage = Workspace(ws.slug, tx.root)
        shutil.copyfile(ws.meta_path, stage.meta_path)       # rend les chemins relatifs au mini-espace
        up = tx.root / upload_relative
        up.parent.mkdir(parents=True, exist_ok=True)
        if upload_path is not None:
            shutil.copyfile(upload_path, up)
        elif upload_bytes is not None:
            up.write_bytes(upload_bytes)
        else:
            raw.to_csv(up, index=False)

        raw_cfg = build_config(ws, list(df.columns), plan_doc, holidays)
        user_settings.apply(raw_cfg, carried)
        stage.config_path.write_text(yaml.safe_dump(raw_cfg, allow_unicode=True, sort_keys=False),
                                     encoding="utf-8")
        cfg = load_config(stage.config_path)
        for directory in (cfg.data.original_dir, cfg.data.sources_dir):
            directory.resolve().relative_to(tx.root.resolve())   # jamais d'écriture hors de la préparation
            directory.mkdir(parents=True, exist_ok=True)

        out = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))
        for split in ("train", "validation", "test"):
            a, b = plan_doc[split]
            part = out[(out["date"] >= a) & (out["date"] <= b)]
            part.to_csv(cfg.data.original_dir / f"{split}.csv", index=False)
        import_sources(cfg, force=True)

        train = df[df["date"] <= pd.Timestamp(plan_doc["train"][1])]
        train, _ = validate_frame(train, cfg, "train")
        quality = quality_report(train, cfg)
        (tx.root / "quality.json").write_text(
            json.dumps(quality, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        # M03-L04 : rapport de qualité du DÉPÔT et quarantaine (export protégé contre les formules)
        (tx.root / "data_quality.json").write_text(
            json.dumps({**report["data_quality"], "policy": policy.to_document(),
                        "quarantine": quarantine.summary(len(raw_rows)),
                        "assembly": assembly_doc.get("summary")}, ensure_ascii=False,
                       allow_nan=False, indent=1), encoding="utf-8")
        (tx.root / "quarantine.csv").write_text(quarantine.to_csv(raw_rows), encoding="utf-8-sig")
        # M03-L05 : rapport d'assemblage, lignes mises de côté par décision, libellés d'affichage
        (tx.root / "assembly.json").write_text(json.dumps(assembly_doc, ensure_ascii=False, allow_nan=False,
                                                          indent=1), encoding="utf-8")
        (tx.root / "assembly_set_aside.csv").write_text(_set_aside_csv(assembly_set_aside), encoding="utf-8-sig")
        units_doc = _merge_units(ws, df, deposit_units, keep_parent=parent is not None and chosen != "replace")
        (tx.root / "labels.json").write_text(json.dumps({**labels, **({"units": units_doc} if units_doc else {})},
                                                        ensure_ascii=False, allow_nan=False), encoding="utf-8")

        upload_kind = "assembled" if assembly else ("file" if (upload_path is not None or upload_bytes is not None)
                                                     else "dataframe")
        stage.update_meta(mapping=mapping, missing_days=missing_days, holidays=holidays, upload=up.name,
                          upload_kind=upload_kind, import_id=import_id, sources=sources_meta,
                          plan={k: v for k, v in plan_doc.items() if k != "overrides"}, stats=stats_doc,
                          notes=notes, proposed_exclusions=quality["corrupted"],
                          proposed_unreliable=quality.get("collapsed_periods", []), reading=reading,
                          mapping_spec=mapping_spec, quality_policy=policy.to_document())

        (tx.root / user_settings.SETTINGS).write_text(user_settings.document(carried, audit.get("actor", "")),
                                                      encoding="utf-8")
        if raw_sources is None:
            raw_sources = ([] if assembly else
                           [{"path": upload_path, "bytes": upload_bytes, "name": upload_name,
                             "kind": "upload" if upload_kind == "file" else "dataframe",
                             "provenance": "fichier déposé" if upload_kind == "file" else
                             "table fournie par programme (pas un fichier d'entreprise)"}])
            if upload_kind == "dataframe":
                raw_sources[0]["bytes"] = up.read_bytes()
        lineage_doc = {"base_version": current and current["dataset_version_id"],
                       "base_event": current and current["event_id"], "mode": chosen, "outcome": outcome,
                       "mode_requested": mode, "deposit_facts_sha256": deposit_sha, "delta": summary,
                       "applied": stats, "plan": token, "parent": parent,
                       "parent_fingerprints": fp_cache.get("before")}
        published = _stage_version(ws, tx, stage, df=out, plan=plan_doc, report=report, policy=policy,
                                   mapping_spec=mapping_spec, assembly=assembly, reading=reading,
                                   missing_days=missing_days, holidays=holidays, numbers=number_conventions,
                                   orders=date_orders, raw_sources=raw_sources, logical_sources=logical_sources,
                                   upload_kind=upload_kind, upload_relative=up, import_id=import_id, audit=audit,
                                   lineage=lineage_doc, typed=df)

        # validation complète de l'état préparé avant de toucher à l'espace
        verify_checksums(load_config(stage.config_path))
        staged_bytes = sum(p.stat().st_size for p in tx.root.rglob("*") if p.is_file())
        versions.ensure_space(ws.path, staged_bytes)
        if storage_check is not None:       # quota de l'organisation (estimation prudente : tout le préparé)
            storage_check(staged_bytes)
        tx.publish(["data/original", "data/sources", upload_relative.as_posix(), "pipeline.yaml",
                    "quality.json", "data_quality.json", "quarantine.csv", "assembly.json",
                    "assembly_set_aside.csv", "labels.json", user_settings.SETTINGS, *published["components"],
                    "workspace.json"])
    try:
        versions.append_audit(ws.path, {**published["pointer"], "type": "import", "import_id": import_id})
    except OSError:
        pass                                # le pointeur est publié ; recover_audit complétera le journal
    return {"plan": plan_doc, **{**report, "stats": stats_doc, "notes": notes}, "quality": quality,
            "dataset_version_id": published["dataset_version_id"], "import_id": import_id,
            "version_reused": published["reused"], "outcome": outcome, "mode": chosen, "delta": summary,
            "applied": stats, "fingerprints": published["fingerprints"],
            "base_version": current and current["dataset_version_id"]}


def _on_date(iso: Optional[str]) -> str:
    if not iso:
        return ""
    return f" le {iso[8:10]}/{iso[5:7]}/{iso[:4]}"


def _stats(df: pd.DataFrame, deposit_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Statistiques du jeu PUBLIÉ (après ajout ou correction), avec celles du dépôt."""
    end = pd.Timestamp(df["date"].max())
    start = pd.Timestamp(df["date"].min())
    return {**deposit_stats,
            "rows_out": int(len(df)), "n_series": int(df.groupby(["store_id", "product_id"]).ngroups),
            "n_stores": int(df["store_id"].nunique()), "n_products": int(df["product_id"].nunique()),
            "start": str(start.date()), "end": str(end.date()), "days": int((end - start).days) + 1,
            "zero_share": round(float((df["quantity"] == 0).mean()), 4),
            "stockout_days": int((df["stock"] <= 0).sum()) if "stock" in df else None,
            "deposit": {k: deposit_stats.get(k) for k in ("rows_in", "rows_out", "start", "end", "n_series")}}


def _mode_notes(mode: str, stats: Dict[str, Any], summary: Dict[str, Any]) -> List[str]:
    n = clean._int
    if mode == "append" and summary["counts"]["parent_only"]:
        return [f"Ajout : {n(stats['added'])} jour(s) de vente ajouté(s) ; vos {n(stats['kept'])} jours déjà "
                "importés sont inchangés."]
    if mode == "correction":
        sc = stats.get("scope") or {}
        return [f"Correction du {sc.get('start')} au {sc.get('end')} ({', '.join(sc.get('stores') or [])}) : "
                f"{n(stats['replaced'])} jour(s) remplacé(s), {n(stats['added'])} ajouté(s), "
                f"{n(stats['removed'])} retiré(s) ; le reste de votre historique est inchangé."]
    if mode == "replace" and summary["counts"]["parent_only"] + summary["counts"]["identical"] \
            + summary["counts"]["changed"]:
        return ["Remplacement complet : ce fichier devient votre historique ; la version précédente reste "
                "restaurable (page Données, « Versions de vos données »)."]
    return []


def _stage_version(ws: Workspace, tx: ImportTransaction, stage: Workspace, *, df: pd.DataFrame, plan, report,
                   policy, mapping_spec, assembly, reading, missing_days, holidays, numbers, orders,
                   raw_sources, logical_sources, upload_kind, upload_relative: Path, import_id: str,
                   audit: Dict[str, Any], lineage: Dict[str, Any], typed: pd.DataFrame) -> Dict[str, Any]:
    """Prépare sous la transaction : sources brutes, version de données, manifeste d'import, pointeur.
    Renvoie les composants à publier (dans l'ordre : sources, import, version, pointeur).

    M03-L07 : l'identité de la version est celle de son CONTENU (ventes publiées exactes, découpage, choix qui
    changent les données ou la configuration générée) ; les sources, la correspondance des colonnes et les
    décisions de qualité décrivent l'ÉVÉNEMENT d'import (manifeste d'import), pas la version. La lignée
    (version de départ, mode, delta) est enregistrée dans l'événement : une version réutilisée n'est jamais
    modifiée et aucun cycle n'est créé entre versions."""
    from src.ingestion import delta as dmod
    from src.ingestion.contract import CONTRACT_VERSION
    from src.ingestion.ids import canonical_fingerprint
    components: List[str] = []
    stored: List[Dict[str, Any]] = []
    for src in raw_sources or []:
        payload = src.get("bytes") if src.get("bytes") is not None else src.get("path")
        if payload is None:
            continue
        blob = versions.stage_blob(ws.path, tx.root, payload)
        if blob["new"] and blob["relative"] not in components:
            components.append(blob["relative"])
        name = str(src.get("name") or "")
        stored.append({"sha256": blob["sha256"], "size": blob["size"], "name": name,
                       "format": (Path(name).suffix.lstrip(".").lower() or "inconnu"),
                       "kind": src.get("kind") or "upload", "provenance": src.get("provenance") or ""})
    assembled_sha = versions.sha256_file(upload_relative) if upload_kind == "assembled" else None
    plan_doc = (assembly or {}).get("plan") or {}
    identity_inputs = {
        "identity_basis": "content",
        "contract_version": CONTRACT_VERSION,
        "import_choices": {"missing_days": missing_days, "holidays": holidays},
        "data": {"fingerprint": canonical_fingerprint(df), "rows": int(len(df)), "columns": list(df.columns)},
        "splits": {k: list(v) for k, v in plan.items() if k in versions.SPLITS},
        "granularity": "day",
    }
    splits = {}
    for name in versions.SPLITS:
        data = (stage.path / "data" / "original" / f"{name}.csv").read_bytes()
        a, b = plan[name]
        splits[name] = {"bytes": data, "period": [str(a)[:10], str(b)[:10]],
                        "rows": max(0, data.count(b"\n") - 1)}
    meta = json.loads(stage.meta_path.read_text(encoding="utf-8"))
    import_meta = {k: meta.get(k) for k in versions.IMPORT_META_FIELDS if k in meta}
    metadata = {name: (stage.path / name).read_bytes() for name in versions.REPORT_FILES}
    metadata["pipeline.yaml"] = stage.config_path.read_bytes()
    metadata["workspace_meta.json"] = json.dumps(import_meta, ensure_ascii=False, sort_keys=True, default=str,
                                                 allow_nan=False).encode("utf-8")
    after = dmod.series_month_fingerprints(typed)
    compressed = {"series_month_fingerprints.json.gz": json.dumps(after, sort_keys=True).encode("utf-8")}
    series = int(df[["store_id", "product_id"]].drop_duplicates().shape[0]) \
        if {"store_id", "product_id"} <= set(df.columns) else None
    summary = {"kind": "assembly" if assembly else "import", "rows": int(len(df)), "series": series,
               "period": [str(df["date"].min())[:10], str(df["date"].max())[:10]] if len(df) else None,
               "sources": [{k: s[k] for k in ("name", "sha256", "size", "format", "kind")} for s in stored],
               "assembled_input_sha256": assembled_sha,
               "quality": (report.get("data_quality") or {}).get("counts"),
               "note": "sources et décisions de l'import qui a créé cette version (informatif, hors identité)"}
    vid, _ = versions.compute_identity(identity_inputs)[:2]
    reused = (ws.path / versions.DATASETS_DIR / vid).is_dir()
    if reused:
        problems = versions.verify_version(ws.path, vid, deep=True)
        if problems:
            raise versions.VersionError("version_corrupted", "La version identique déjà conservée est altérée : "
                                        "import refusé.", problems)
        manifest = versions.load_manifest(ws.path, vid)
        for name in versions.REPORT_FILES:          # vues = contenu exact de la version réactivée
            (stage.path / name).write_bytes(versions.read_version_file(ws.path, vid, f"metadata/{name}", manifest))
    else:
        vid, manifest = versions.write_version(
            tx.root, identity_inputs=identity_inputs, sales_csv=df.to_csv(index=False).encode("utf-8"),
            splits=splits, metadata=metadata, summary=summary, compressed=compressed,
            audit={"created_at": versions._now(), "import_id": import_id, "actor": audit.get("actor", ""),
                   "organization_id": audit.get("organization_id")})
        components.append(f"{versions.DATASETS_DIR}/{vid}")
    parent = lineage.pop("parent", None)
    parent_fingerprints = lineage.pop("parent_fingerprints", None)
    fingerprints = None
    if parent is not None:
        # M03-L08 : empreintes de la version de départ déjà calculées par le contrôle hors portée (même table)
        before = parent_fingerprints if parent_fingerprints is not None else dmod.series_month_fingerprints(parent)
        fingerprints = dmod.unchanged_months(before, after)
        changed = sorted(f"{k.replace(chr(31), ' / ')} {m}" for k in set(before) | set(after)
                         for m in set(before.get(k, {})) | set(after.get(k, {}))
                         if before.get(k, {}).get(m) != after.get(k, {}).get(m))
        fingerprints["changed_list"] = changed[:200]
    import_doc = {"schema": versions.IMPORT_SCHEMA, "import_id": import_id, "dataset_version_id": vid,
                  "version_reused": reused, "workspace": ws.slug, "organization_id": audit.get("organization_id"),
                  "actor": audit.get("actor", ""), "upload_id": audit.get("upload_id"), "created_at": versions._now(),
                  "raw_sources": stored, "logical_sources": logical_sources or [],
                  "assembled_input": ({"sha256": assembled_sha, "note": "table assemblée par Horizon : ce n'est pas un "
                                       "fichier de l'entreprise"} if assembled_sha else None),
                  "reading": reading, "mapping_spec": mapping_spec, "assembly_plan": plan_doc or None,
                  "decisions": (report.get("data_quality") or {}).get("decisions"),
                  "quality_policy": policy.to_document(),
                  "number_conventions": dict(numbers or {}), "date_orders": dict(orders or {}),
                  **lineage, "series_month_fingerprints": fingerprints}
    import_dir = tx.root / versions.IMPORTS_DIR / import_id
    import_dir.mkdir(parents=True)
    (import_dir / "manifest.json").write_text(json.dumps(import_doc, ensure_ascii=False, indent=1, default=str,
                                                         allow_nan=False), encoding="utf-8")
    components.append(f"{versions.IMPORTS_DIR}/{import_id}")
    stage.update_meta(dataset_version_id=vid)
    previous = versions.read_current(ws.path)
    pointer = versions.pointer_document(
        vid, versions.sha256_file((tx.root if not reused else ws.path) / versions.DATASETS_DIR / vid / "manifest.json"),
        actor=audit.get("actor", ""), reason="import", previous=previous and previous["dataset_version_id"],
        mode=lineage.get("mode"), import_id=import_id)
    versions.write_pointer(tx.root, pointer)
    components.append(versions.CURRENT)
    return {"components": components, "pointer": pointer, "dataset_version_id": vid, "reused": reused,
            "fingerprints": fingerprints}


ASSEMBLY_SCHEMA = "1.0"


def _assembly_document(assembly: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Document publié `assembly.json` : vide pour un fichier seul ; pour un assemblage, le plan vérifié, les
    sources, les conflits et décisions, les rattachements (cardinalités) et le bilan de conservation. Les
    diagnostics des tableaux complémentaires restent séparés de ceux des ventes (`data_quality.json`)."""
    if not assembly:
        return {"schema_version": ASSEMBLY_SCHEMA, "kind": "single_file", "summary": None}
    from src.ingestion.assembly.plan import strict
    cons = assembly.get("conservation") or {}
    doc = {"schema_version": ASSEMBLY_SCHEMA, "kind": "assembly",
           "plan": assembly.get("plan"),
           "sources": [{k: t.get(k) for k in ("name", "role", "rows", "used", "period", "notes", "problem")}
                       for t in assembly.get("tables", [])],
           "conflicts": assembly.get("conflicts", []), "decisions": assembly.get("decisions_applied", {}),
           "relations": assembly.get("relations", []), "conservation": cons,
           "set_aside": assembly.get("set_aside"), "findings": assembly.get("findings", [])}
    doc["summary"] = {"plan_fingerprint": (assembly.get("plan") or {}).get("fingerprint"),
                      "sources": len(doc["sources"]), "conflicts": len(doc["conflicts"]),
                      "decisions": len(doc["decisions"]), "conservation_complete": bool(cons.get("complete")),
                      "rows_in": (cons.get("summary") or {}).get("rows_in"),
                      "rows_out": (cons.get("summary") or {}).get("rows_out"),
                      "rows_set_aside": (cons.get("summary") or {}).get("rows_set_aside")}
    return strict(doc)


def _set_aside_csv(path: Optional[Path]) -> str:
    if path is None or not Path(path).is_file():
        return "_source;_record;date;store_id;product_id;quantity;reason\n"
    return Path(path).read_text(encoding="utf-8-sig")


def upgrade_config(ws: Workspace) -> bool:
    """Met la configuration d'un espace au niveau actuel avant un entraînement (M03-L07, ING-06).

    Migrations VERSIONNÉES (`config_migrations`, clé `config_revision`), appliquées une seule fois : prix tiré
    des ventes traité comme « reporté » (correction de fuite), puis modèles et sélection par défaut actuels —
    SAUF les valeurs choisies par l'utilisateur, capturées dans `settings.yaml` (`model_settings`) et
    réappliquées. Idempotente : un second appel ne change rien. Données et choix de l'utilisateur
    (exclusions, périodes non fiables, pays, profil d'historique) inchangés. Configuration ou réglages
    illisibles : erreur (`ConfigUnreadable`, `SettingsUnreadable`), rien n'est réécrit."""
    from src.workspace import config_migrations
    raw = config_migrations.read_strict(ws.config_path)
    values = user_settings.read(ws.path)
    captured = config_migrations.capture_overrides(raw)
    model = config_migrations.merge_overrides(values.get(user_settings.MODEL) or {}, captured)
    upgraded, _applied = config_migrations.migrate(raw, model)
    changed = False
    if model != (values.get(user_settings.MODEL) or {}) and (ws.path / user_settings.SETTINGS).is_file():
        atomic_write_text(ws.path / user_settings.SETTINGS,
                          user_settings.document({**values, user_settings.MODEL: model}, "migration"))
        changed = True
    if yaml.safe_dump(upgraded, sort_keys=True) != yaml.safe_dump(raw, sort_keys=True):
        atomic_write_text(ws.config_path, yaml.safe_dump(upgraded, allow_unicode=True, sort_keys=False))
        changed = True
    return changed


def set_unreliable(ws: Workspace, periods: List[Dict[str, str]], actor: str = "") -> None:
    """Écrit les périodes non fiables validées par l'utilisateur (cible inconnue sur ces jours) : réglage
    conservé dans `settings.yaml`, appliqué à la configuration effective (M03-L06)."""
    user_settings.write(ws, {"unreliable_periods": [dict(p) for p in periods]}, actor)


def set_exclusions(ws: Workspace, keys: List[str], reason: str = "exclue par l'utilisateur après l'audit qualité"):
    """Écrit la quarantaine décidée par l'utilisateur dans la configuration de l'espace."""
    excl = []
    for k in keys:
        store, prod = k.split(" / ", 1)
        excl.append({"store_id": store, "product_id": prod, "reason": reason})
    user_settings.write(ws, {"excluded_series": excl})
