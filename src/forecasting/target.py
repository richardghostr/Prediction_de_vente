"""Préparation scientifique de la cible (M04-L01, défaut ML-08).

Couche distincte de l'ingestion (M03) : elle LIT les colonnes publiées (`day_status`, `quantity_returned`,
`price_source`, `stock`) sans jamais les modifier, et décide, ligne par ligne et selon une politique
explicite, si la valeur entre dans l'apprentissage (masque d'entraînement) et/ou dans la mesure de l'erreur
(masque d'évaluation).

Principes :

- **Ventes observées, pas demande.** La cible par défaut est la quantité vendue brute. Un jour de rupture
  n'est qu'une borne basse de la demande : il est censuré (ni appris ni évalué). Aucune demande n'est
  reconstruite.
- **Chronologie exacte.** Une observation non admissible devient NaN ; aucune ligne n'est retirée, aucune
  date ni aucun lag n'est décalé.
- **Rien n'est inventé.** Un jour inconnu, fermé ou invalide n'est jamais un zéro. Un zéro imputé (option
  « zéro vente » choisie à l'import) est une déclaration de l'utilisateur, pas une observation : par défaut il
  est appris mais n'entre pas dans les métriques.
- **Traçable.** La politique, son empreinte et les effectifs (admissibles, exclus par motif, par période) sont
  publiés dans chaque run.

Colonnes produites : la colonne cible (`cfg.data.target`) porte la valeur d'APPRENTISSAGE ; `EVAL_TARGET`
porte la valeur d'ÉVALUATION. Les deux sont NaN hors de leur masque.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.load import DataValidationError, unreliable_mask

EVAL_TARGET = "_eval_target"
POLICY_VERSION = 1

OBSERVED, EXPLICIT_ZERO, UNKNOWN, IMPUTED = "observed", "explicit_zero", "unknown", "imputed"
CLOSED, STOCKOUT, INVALID = "closed", "stockout", "invalid"
DAY_STATUSES = (OBSERVED, EXPLICIT_ZERO, UNKNOWN, IMPUTED, CLOSED, STOCKOUT, INVALID)

KINDS = ("gross", "net")
IMPUTED_MODES = ("train_only", "admit", "exclude")

# motifs d'exclusion (stables : publiés dans les runs)
M_UNKNOWN, M_CLOSED, M_STOCKOUT, M_INVALID = "jour_inconnu", "jour_ferme", "rupture_demande_censuree", "jour_invalide"
M_IMPUTED, M_UNRELIABLE, M_NET_NEG, M_MISSING = "zero_impute", "periode_non_fiable", "net_negatif", "valeur_absente"


@dataclass(frozen=True)
class Rule:
    train: bool
    eval: bool
    motif: Optional[str] = None


@dataclass(frozen=True)
class TargetPolicy:
    """`kind` : « gross » (ventes brutes, défaut) ou « net » (brutes − retours du jour).
    `imputed` : traitement des zéros imputés — « train_only » (défaut), « admit » ou « exclude »."""
    kind: str = "gross"
    imputed: str = "train_only"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise DataValidationError(f"Cible « {self.kind} » inconnue : valeurs possibles {', '.join(KINDS)}.")
        if self.imputed not in IMPUTED_MODES:
            raise DataValidationError(f"Traitement des zéros imputés « {self.imputed} » inconnu : valeurs "
                                      f"possibles {', '.join(IMPUTED_MODES)}.")

    @classmethod
    def from_mapping(cls, raw: Optional[Dict[str, Any]]) -> "TargetPolicy":
        raw = dict(raw or {})
        unknown = set(raw) - {"kind", "imputed"}
        if unknown:
            raise DataValidationError(f"Configuration de la cible : clé(s) inconnue(s) {sorted(unknown)}.")
        return cls(**{k: str(v) for k, v in raw.items()})

    @classmethod
    def from_config(cls, cfg) -> "TargetPolicy":
        return cls.from_mapping((getattr(cfg, "raw", None) or {}).get("target"))

    def rules(self) -> Dict[str, Rule]:
        imputed = {"train_only": Rule(True, False, M_IMPUTED), "admit": Rule(True, True),
                   "exclude": Rule(False, False, M_IMPUTED)}[self.imputed]
        return {OBSERVED: Rule(True, True), EXPLICIT_ZERO: Rule(True, True), IMPUTED: imputed,
                UNKNOWN: Rule(False, False, M_UNKNOWN), CLOSED: Rule(False, False, M_CLOSED),
                STOCKOUT: Rule(False, False, M_STOCKOUT), INVALID: Rule(False, False, M_INVALID)}

    def to_dict(self) -> Dict[str, Any]:
        return {"version": POLICY_VERSION, "kind": self.kind, "imputed": self.imputed,
                "rules": {s: {"train": r.train, "eval": r.eval, "motif": r.motif} for s, r in self.rules().items()},
                "unreliable_periods": {"train": False, "eval": False, "motif": M_UNRELIABLE},
                "net_negative": {"train": False, "eval": False, "motif": M_NET_NEG}}

    def fingerprint(self) -> str:
        doc = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(doc.encode("ascii")).hexdigest()


def _statuses(df: pd.DataFrame, target: str, stock_col: Optional[str]) -> Tuple[pd.Series, Dict[str, int]]:
    y = df[target]
    derived = np.where(y.isna(), UNKNOWN, np.where(y == 0, EXPLICIT_ZERO, OBSERVED))
    if "day_status" in df.columns:
        published = df["day_status"]
        has = published.notna() & (published.astype(str) != "")
        status = pd.Series(np.where(has, published.astype(str), derived), index=df.index, dtype=object)
        n_derived = int((~has).sum())
    else:
        status = pd.Series(derived, index=df.index, dtype=object)
        n_derived = len(df)
    bad = sorted(set(status.unique()) - set(DAY_STATUSES))
    if bad:
        raise DataValidationError(f"Statut(s) de jour inconnu(s) : {bad[:5]}.")
    n_stock = 0
    if stock_col and stock_col in df.columns:       # données antérieures à M03-L04 : rupture lue dans le stock
        stock = pd.to_numeric(df[stock_col], errors="coerce")
        m = (stock <= 0) & y.notna() & status.isin([OBSERVED, EXPLICIT_ZERO])
        n_stock = int(m.sum())
        status[m] = STOCKOUT
    return status, {"published": len(df) - n_derived, "derived": n_derived, "stockout_from_stock": n_stock}


def _counts(series: pd.Series) -> Dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def prepare(df: pd.DataFrame, cfg, policy: Optional[TargetPolicy] = None,
            split_col: Optional[str] = "split") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Applique la politique : renvoie (copie du cadre avec cible d'apprentissage et `EVAL_TARGET`, rapport).
    Le cadre d'entrée n'est jamais modifié ; les lignes et leur ordre sont conservés."""
    d = cfg.data
    policy = policy or TargetPolicy.from_config(cfg)
    rules = policy.rules()
    out = df.copy()
    status, source = _statuses(out, d.target, d.stock_col)

    gross = pd.to_numeric(out[d.target], errors="coerce").astype(float)
    has_returns = "quantity_returned" in out.columns
    returned = pd.to_numeric(out["quantity_returned"], errors="coerce").fillna(0.0) if has_returns \
        else pd.Series(0.0, index=out.index)
    value = gross - returned if policy.kind == "net" else gross

    train_ok = status.map(lambda s: rules[s].train).astype(bool)
    eval_ok = status.map(lambda s: rules[s].eval).astype(bool)
    motif = status.map(lambda s: rules[s].motif)

    unreliable = unreliable_mask(out, cfg) & status.isin([OBSERVED, EXPLICIT_ZERO, IMPUTED, STOCKOUT])
    net_neg = value < 0
    missing = value.isna() & train_ok
    for m, name in ((missing, M_MISSING), (net_neg, M_NET_NEG), (unreliable, M_UNRELIABLE)):
        train_ok &= ~m
        eval_ok &= ~m
        motif = motif.where(~m, name)          # le dernier motif l'emporte : période non fiable d'abord

    out[d.target] = value.where(train_ok)
    out[EVAL_TARGET] = value.where(eval_ok)

    def side(ok: pd.Series) -> Dict[str, Any]:
        return {"admissible": int(ok.sum()), "volume": float(value[ok].sum()),
                "excluded": _counts(motif[~ok & motif.notna()])}

    prices = None
    if "price_source" in out.columns:
        known = out["price_source"].astype(str).isin(["observed", "carried"])
        prices = {"price_source": _counts(out["price_source"].fillna("non_renseigne").astype(str)),
                  "train_admissible_without_known_price": int((train_ok & ~known).sum())}
    elif "price" in out.columns:
        prices = {"price_source": None, "train_admissible_without_known_price": int((train_ok & out["price"].isna()).sum())}

    report: Dict[str, Any] = {
        "policy": policy.to_dict(), "policy_sha256": policy.fingerprint(),
        "target": {"column": d.target, "kind": policy.kind,
                   "meaning": "ventes observées brutes (pas la demande)" if policy.kind == "gross"
                   else "ventes observées nettes des retours du jour (pas la demande)"},
        "rows": int(len(out)), "status_counts": _counts(status), "status_source": source,
        "train": side(train_ok), "eval": side(eval_ok),
        "returns": {"column": has_returns, "units_returned": float(returned.sum()),
                    "days_return_without_sale": int(((gross == 0) & (returned > 0)).sum()),
                    "note": None if has_returns else
                    "aucune colonne quantity_returned : ventes nettes = ventes publiées (retours non séparés)"},
        "prices": prices,
    }
    if split_col and split_col in out.columns:
        report["by_split"] = {
            str(s): {"rows": int(g.sum()), "train_admissible": int((train_ok & g).sum()),
                     "eval_admissible": int((eval_ok & g).sum()),
                     "train_excluded": _counts(motif[g & ~train_ok & motif.notna()]),
                     "eval_excluded": _counts(motif[g & ~eval_ok & motif.notna()])}
            for s in out[split_col].dropna().unique() for g in [out[split_col] == s]}
    return out, report


def policy_of_run(run: Dict[str, Any]) -> TargetPolicy:
    """Politique d'un run ; un run antérieur à L01 a été entraîné avec la politique par défaut (même masque
    d'apprentissage : seuls les jours inconnus, ruptures et périodes non fiables étaient écartés)."""
    pol = (run.get("target") or {}).get("policy")
    return TargetPolicy.from_mapping({k: pol[k] for k in ("kind", "imputed")}) if pol else TargetPolicy()


def require_same_policy(run: Dict[str, Any], report: Dict[str, Any]) -> None:
    """Un run est évalué et mis en production avec la politique de cible de son entraînement. Run antérieur à
    L01 : politique par défaut implicite (voir `policy_of_run`)."""
    expected = policy_of_run(run).fingerprint()
    if report.get("policy_sha256") != expected:
        raise RuntimeError("La politique de cible a changé depuis l'entraînement de ce run (configuration "
                           "« target ») : relancez l'entraînement.")
