"""Validation vectorisée d'un tableau de lignes au contrat `horizon.sales` (lot M03-L01, D16).

`validate_frame(df, metadata)` applique chaque règle sur des colonnes entières (pandas / numpy) et
renvoie des violations **agrégées** par règle et par champ : code, gravité, nombre de lignes, quelques
index d'exemple. Aucun objet n'est créé par ligne : le coût reste linéaire et borné pour 10⁶ lignes.

La fonction ne modifie jamais le tableau reçu et ne corrige rien : elle constate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.contract import (
    ALL_PRODUCTS, EXTENSION_PREFIX, FIELD_BY_NAME, MAX_DECIMALS, MONEY_MEASURES, PRIMARY_KEY,
    QUANTITY_MEASURES, QUANTITY_TOLERANCE, REQUIRED_COLUMNS, RESERVED_PREFIX, SINGLE_ENTITY,
    DatasetMetadata, ObservationStatus, Severity, metadata_problems,
)

MAX_EXAMPLES = 5
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNIT_LIKE = ("unit", "pack")


@dataclass(frozen=True)
class Violation:
    code: str
    severity: Severity
    field: Optional[str]
    count: int
    message: str
    examples: Tuple[int, ...] = ()        # positions (0-based) des premières lignes concernées

    def to_document(self) -> Dict[str, object]:
        return {"code": self.code, "severity": self.severity.value, "field": self.field, "count": self.count,
                "message": self.message, "examples": list(self.examples)}


@dataclass
class ValidationReport:
    rows: int
    violations: List[Violation] = field(default_factory=list)

    @property
    def errors(self) -> List[Violation]:
        return [v for v in self.violations if v.severity == Severity.ERROR]

    @property
    def warnings(self) -> List[Violation]:
        return [v for v in self.violations if v.severity == Severity.WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def quality_level(self) -> str:
        return "bloquant" if self.errors else ("avec avertissements" if self.warnings else "conforme")

    def codes(self, severity: Optional[Severity] = None) -> List[str]:
        return sorted({v.code for v in self.violations if severity is None or v.severity == severity})

    def by_field(self) -> Dict[Optional[str], List[Violation]]:
        out: Dict[Optional[str], List[Violation]] = {}
        for v in self.violations:
            out.setdefault(v.field, []).append(v)
        return out

    def to_document(self) -> Dict[str, object]:
        return {"rows": self.rows, "quality_level": self.quality_level,
                "violations": [v.to_document() for v in self.violations]}


class _Collector:
    def __init__(self, n: int):
        self.report = ValidationReport(rows=n)

    def add(self, code: str, severity: Severity, fld: Optional[str], mask, message: str) -> None:
        if isinstance(mask, (bool, np.bool_)):
            if mask:
                self.report.violations.append(Violation(code, severity, fld, 1, message))
            return
        m = np.asarray(mask, dtype=bool)
        count = int(m.sum())
        if count:
            examples = tuple(int(i) for i in np.flatnonzero(m)[:MAX_EXAMPLES])
            self.report.violations.append(Violation(code, severity, fld, count, message, examples))

    def error(self, code, fld, mask, message):
        self.add(code, Severity.ERROR, fld, mask, message)

    def warn(self, code, fld, mask, message):
        self.add(code, Severity.WARNING, fld, mask, message)


# ---------------------------------------------------------------------------
def _not_str(s: pd.Series) -> np.ndarray:
    notna = s.notna().to_numpy()
    if pd.api.types.infer_dtype(s, skipna=True) in ("string", "empty"):
        return np.zeros(len(s), dtype=bool)
    return notna & ~s.map(lambda v: isinstance(v, str)).to_numpy(dtype=bool)


def _as_float(s: pd.Series) -> Optional[np.ndarray]:
    """Mesure numérique → tableau float ; None si la colonne n'est pas numérique (texte, booléen…)."""
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return None
    return s.to_numpy(dtype="float64", na_value=np.nan)


def _check_identifiers(c: _Collector, df: pd.DataFrame, meta: DatasetMetadata) -> None:
    for name, reserved, implicit in (("entity_id", SINGLE_ENTITY, meta.entity_implicit),
                                     ("product_id", ALL_PRODUCTS, meta.product_aggregate)):
        if name not in df:
            continue
        s = df[name]
        bad_type = _not_str(s)
        c.error("identifier_not_text", name, bad_type,
                f"{name} doit être du texte (zéros initiaux et grands nombres conservés), jamais un nombre.")
        txt = s.where(~bad_type).astype("string")
        empty = txt.isna().to_numpy() & ~bad_type | (txt.str.strip() == "").fillna(False).to_numpy(dtype=bool)
        c.error("identifier_empty", name, empty, f"{name} vide.")
        c.error("identifier_untrimmed", name, (txt != txt.str.strip()).fillna(False).to_numpy(dtype=bool),
                f"{name} avec espaces de bord : la forme canonique est sans espace de bord.")
        starts = txt.str.startswith(RESERVED_PREFIX).fillna(False).to_numpy(dtype=bool)
        is_reserved = (txt == reserved).fillna(False).to_numpy(dtype=bool)
        if implicit:
            c.error("implicit_level_mismatch", name, ~is_reserved & ~empty & ~bad_type,
                    f"Niveau implicite déclaré : toutes les lignes doivent porter {reserved!r}.")
        else:
            c.error("reserved_identifier", name, starts,
                    f"Les identifiants commençant par {RESERVED_PREFIX!r} sont réservés au système "
                    f"({reserved!r} exige une déclaration explicite au niveau du jeu de données).")


def _check_dates(c: _Collector, s: pd.Series) -> None:
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        c.error("date_timezone", "date", np.ones(len(s), dtype=bool),
                "Date avec fuseau : le contrat attend le jour civil local de l'entité, sans fuseau.")
        return
    if pd.api.types.is_datetime64_dtype(s):
        nat = s.isna().to_numpy()
        c.error("date_invalid", "date", nat, "Date absente ou invalide.")
        c.error("date_has_time", "date", (~nat) & (s != s.dt.normalize()).to_numpy(),
                "Date avec heure : le contrat attend un jour (AAAA-MM-JJ).")
        return
    if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
        txt = s.astype("string")
        shape = txt.str.match(_ISO_DAY).fillna(False).to_numpy(dtype=bool)
        parsed = pd.to_datetime(txt.where(shape), format="%Y-%m-%d", errors="coerce")
        c.error("date_invalid", "date", ~shape | parsed.isna().to_numpy(),
                "Date invalide : AAAA-MM-JJ attendu (date réelle du calendrier).")
        return
    c.error("date_invalid", "date", np.ones(len(s), dtype=bool), f"Type de date non pris en charge : {s.dtype}.")


def _check_measures(c: _Collector, df: pd.DataFrame) -> Dict[str, np.ndarray]:
    values: Dict[str, np.ndarray] = {}
    for f in FIELD_BY_NAME.values():
        if f.dtype != "decimal" or f.name not in df:
            continue
        arr = _as_float(df[f.name])
        if arr is None:
            c.error("measure_not_numeric", f.name, df[f.name].notna().to_numpy(),
                    f"{f.name} doit être numérique (les textes « 1,5 » sont convertis en amont, jamais ici).")
            continue
        finite = np.isfinite(arr)
        c.error("non_finite", f.name, ~np.isnan(arr) & ~finite, f"{f.name} : valeur infinie interdite.")
        ok = finite
        if f.minimum is not None:
            why = (" (une quantité négative n'est pas automatiquement un retour : elle doit être qualifiée)."
                   if f.kind == "quantity" else ".")
            c.error("below_minimum", f.name, ok & (arr < f.minimum), f"{f.name} doit être ≥ {f.minimum:g}{why}")
        if f.exclusive_minimum is not None:
            c.error("not_positive", f.name, ok & (arr <= f.exclusive_minimum), f"{f.name} doit être > 0.")
        scaled = np.where(ok, arr, 0.0) * 10 ** MAX_DECIMALS
        excess = np.abs(scaled - np.round(scaled)) > np.maximum(1e-6, 1e-12 * np.abs(scaled))
        c.warn("excess_precision", f.name, ok & excess,
               f"{f.name} : plus de {MAX_DECIMALS} décimales (arrondi à décider en amont).")
        if f.name == "source_line":
            c.error("not_integer", f.name, ok & (arr != np.floor(arr)), "source_line doit être entier.")
        values[f.name] = np.where(finite, arr, np.nan)
    return values


def _check_enums_and_flags(c: _Collector, df: pd.DataFrame) -> None:
    for f in FIELD_BY_NAME.values():
        if f.name not in df:
            continue
        s = df[f.name]
        if f.dtype == "enum":
            present = s.notna().to_numpy()
            valid = s.isin(f.enum).to_numpy()
            c.error("enum_invalid", f.name, present & ~valid,
                    f"{f.name} : valeur hors liste ({', '.join(f.enum)}).")
            if not f.nullable:
                c.error("value_missing", f.name, ~present, f"{f.name} obligatoire sur chaque ligne.")
        elif f.dtype == "boolean":
            if pd.api.types.is_bool_dtype(s):
                continue
            bad = s.notna().to_numpy() & ~s.map(lambda v: isinstance(v, (bool, np.bool_))).to_numpy(dtype=bool)
            c.error("flag_not_boolean", f.name, bad, f"{f.name} doit être vrai/faux (pas 0/1 ni un taux).")


def _check_rules(c: _Collector, df: pd.DataFrame, meta: DatasetMetadata, num: Dict[str, np.ndarray]) -> None:
    n = len(df)
    status = (df["observation_status"].astype(object).where(df["observation_status"].notna(), "")
              .astype(str).to_numpy() if "observation_status" in df else np.full(n, "", dtype=object))
    qcols = [q for q in QUANTITY_MEASURES if q in num]
    if qcols:
        q = np.column_stack([num[k] for k in qcols])
        any_q = (~np.isnan(q)).any(axis=1)
        nonzero = (~np.isnan(q) & (q != 0)).any(axis=1)
    else:
        any_q = nonzero = np.zeros(n, dtype=bool)

    def st(*values: ObservationStatus) -> np.ndarray:
        return np.isin(status, [v.value for v in values])

    c.error("status_value_conflict", "observation_status", st(ObservationStatus.MISSING, ObservationStatus.INVALID)
            & any_q, "Statut « missing »/« invalid » : les quantités doivent être vides (inconnues), pas renseignées.")
    c.error("status_value_conflict", "observation_status", st(ObservationStatus.EXPLICIT_ZERO) & (~any_q | nonzero),
            "Statut « explicit_zero » : quantités fournies et toutes nulles.")
    c.error("status_value_conflict", "observation_status", st(ObservationStatus.OBSERVED) & ~nonzero,
            "Statut « observed » : au moins une quantité non nulle attendue (sinon « explicit_zero » ou « missing »).")
    c.error("status_value_conflict", "observation_status", st(ObservationStatus.CLOSED) & nonzero,
            "Statut « closed » : aucune quantité non nulle possible.")
    if meta.imputation_policy is None:
        c.error("imputation_policy_missing", "observation_status", st(ObservationStatus.IMPUTED),
                "Lignes imputées sans politique d'imputation déclarée : imputation silencieuse interdite.")

    if all(k in num for k in ("quantity_sold", "quantity_returned", "quantity_net")):
        s, r, t = num["quantity_sold"], num["quantity_returned"], num["quantity_net"]
        full = ~np.isnan(s) & ~np.isnan(r) & ~np.isnan(t)
        c.error("net_inconsistent", "quantity_net", full & (np.abs(t - (s - r)) > QUANTITY_TOLERANCE),
                "quantity_net ≠ quantity_sold − quantity_returned.")

    money = [m for m in ("revenue_gross", "revenue_net") if m in num]
    if money:
        any_money = np.column_stack([~np.isnan(num[m]) for m in money]).any(axis=1)
        known_status = ~st(ObservationStatus.MISSING, ObservationStatus.INVALID, ObservationStatus.CLOSED)
        c.error("amount_without_quantity", "quantity_sold", any_money & ~any_q & known_status,
                "Montant sans quantité : un chiffre d'affaires n'est jamais une quantité ni converti en silence.")
    if meta.target_measure and meta.target_measure in num:
        c.warn("target_unknown", meta.target_measure,
               st(ObservationStatus.OBSERVED, ObservationStatus.EXPLICIT_ZERO) & np.isnan(num[meta.target_measure]),
               f"Ligne observée sans valeur de la cible {meta.target_measure}.")
    if all(k in num for k in ("unit_price", "quantity_sold", "revenue_gross")):
        p, s, g = num["unit_price"], num["quantity_sold"], num["revenue_gross"]
        both = ~np.isnan(p) & ~np.isnan(s) & ~np.isnan(g) & (g > 0)
        c.warn("revenue_price_mismatch", "revenue_gross", both & (np.abs(p * s - g) > 0.01 * np.abs(g)),
               "revenue_gross diffère de plus de 1 % de unit_price × quantity_sold (remises ?).")
    if "stock_on_hand" in num:
        c.warn("negative_stock", "stock_on_hand", num["stock_on_hand"] < 0, "Stock négatif (écart d'inventaire ?).")

    # unités
    unit_col = df["unit_of_measure"] if "unit_of_measure" in df else None
    if unit_col is not None and "product_id" in df:
        per = pd.DataFrame({"p": df["product_id"].to_numpy(), "u": unit_col.to_numpy()}).dropna()
        mixed = per.groupby("p")["u"].nunique()
        bad_products = set(mixed[mixed > 1].index)
        c.error("unit_mixed", "unit_of_measure", df["product_id"].isin(bad_products).to_numpy(),
                "Plusieurs unités pour un même produit : conversion à décider en amont.")
    if unit_col is None:
        effective_unit = np.full(n, meta.unit_of_measure, dtype=object)
    else:
        effective_unit = unit_col.astype(object).where(unit_col.notna(), meta.unit_of_measure).to_numpy(dtype=object)
    unit_like = np.isin(effective_unit, list(_UNIT_LIKE))
    for qname in qcols:
        v = num[qname]
        c.warn("fractional_units", qname, unit_like & ~np.isnan(v) & (v != np.round(v)),
               f"{qname} fractionnaire pour une unité comptée à la pièce.")

    # devises
    money_cols = [m for m in MONEY_MEASURES if m in df]
    if money_cols:
        has_money = np.column_stack([df[m].notna().to_numpy() for m in money_cols]).any(axis=1)
        if meta.currency is None:
            c.error("currency_missing", "currency", has_money,
                    "Montants sans devise déclarée au niveau du jeu de données.")
    if "currency" in df:
        cur = df["currency"]
        c.error("currency_mixed", "currency", (cur.notna() & (cur != meta.currency)).to_numpy(),
                f"Devise de ligne différente de celle du jeu ({meta.currency}) : une seule devise par version.")

    # clé primaire
    if all(k in df for k in PRIMARY_KEY):
        c.error("duplicate_key", None, df.duplicated(list(PRIMARY_KEY), keep=False).to_numpy(),
                "Plusieurs lignes pour un même (entity_id, product_id, date).")


def validate_frame(df: pd.DataFrame, metadata: DatasetMetadata) -> ValidationReport:
    """Vérifie `df` (une ligne par entité, produit, jour) contre le contrat et ses métadonnées."""
    c = _Collector(len(df))
    for code, fld, message in metadata_problems(metadata):
        c.error(code, fld, True, message)
    if len(df) == 0:
        c.error("empty_dataset", None, True, "Jeu de données vide.")
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            c.error("column_missing", col, True, f"Colonne obligatoire absente : {col}.")
    unknown = [str(x) for x in df.columns if x not in FIELD_BY_NAME and not str(x).startswith(EXTENSION_PREFIX)]
    for col in unknown:
        c.error("column_unknown", col, True,
                f"Colonne {col!r} hors contrat (préfixer par {EXTENSION_PREFIX!r} une extension non interprétée).")
    if not any(q in df.columns for q in QUANTITY_MEASURES):
        c.error("no_quantity_measure", None, True,
                "Aucune mesure de quantité : un jeu de ventes sans quantité n'est pas accepté "
                "(un montant n'est jamais converti en quantité sans décision).")
    if metadata.target_measure and metadata.target_measure not in df.columns:
        c.error("target_missing", metadata.target_measure, True,
                f"Cible déclarée {metadata.target_measure!r} absente du jeu.")
    _check_identifiers(c, df, metadata)
    if "date" in df:
        _check_dates(c, df["date"])
    num = _check_measures(c, df)
    _check_enums_and_flags(c, df)
    _check_rules(c, df, metadata, num)
    return c.report


def assert_valid(df: pd.DataFrame, metadata: DatasetMetadata) -> ValidationReport:
    """Comme validate_frame, mais lève ContractError s'il existe une erreur bloquante."""
    from src.ingestion.contract import ContractError
    report = validate_frame(df, metadata)
    if not report.ok:
        summary = "; ".join(f"{v.code}[{v.field}]×{v.count}" for v in report.errors)
        raise ContractError(f"Jeu non conforme au contrat : {summary}")
    return report


def summarize(violations: Iterable[Violation]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in violations:
        out[v.code] = out.get(v.code, 0) + v.count
    return out
