"""Contrat M04 → M05 (L08-A-BIS, STK-20) : règles UNIQUES de consommation d'une prévision par la chaîne de stock.

Chaque série et chaque décision passent par `check(bundle, ctx)` : la prévision est consommable, ou un motif du
catalogue (`eligibility.CATALOG`) dit pourquoi elle ne l'est pas. Rien n'est supposé compatible en silence :
- organisation, espace, magasin, produit ; run actif ; version des données ; calendrier ;
- date d'émission ≤ fin de t − 1 (sinon écartée) ; origine ; horizon nécessaire = durée de protection + jours écoulés
  depuis l'origine, comparé à l'horizon **évalué** (un horizon commercial n'est pas une preuve) ;
- unité de la prévision = unité de la série (absente ou différente : C) ; devise seulement pour un calcul monétaire ;
- méthode et replis par série (abstention : C ; repli M04 : B ; Z1 : information, traitée par la chaîne) ;
- provenance : seule une prévision `emise` sert une décision ; une reconstitution `historique_simule` sert à
  l'étalonnage seulement ;
- incertitude : intervalles M04 présents ou absents, publiés ; jamais consommés comme quantiles cumulés (aucune somme
  de quantiles journaliers) ; leur absence ne fabrique aucune incertitude (la protection M05 étalonnée reste la seule
  source) ;
- cible : ventes observées (M04) ≠ demande ; publiée en information.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from src.inventory import eligibility as E

VERSION = 1
EMITTED, SIMULATED = "emise", "historique_simule"
MODEL_METHOD = "modele"
ABSTAIN = "abstention"
Z1_METHOD = "zero_observe"
EVALUATED = "évalué"


@dataclass(frozen=True)
class ForecastBundle:
    """Ce que M04 publie pour une décision (une prévision émise et son contexte)."""
    organization_id: str
    workspace: str
    run_id: str
    dataset_version_id: Optional[str]
    issued_at: pd.Timestamp                  # instant d'émission (fin de journée de l'origine au plus tôt)
    origin: pd.Timestamp
    evaluated_horizon: int                   # horizon réellement évalué (jamais l'horizon commercial)
    horizon_status: Mapping[int, str]        # statut mesuré par horizon (ex. {7: "évalué", 90: "non évalué"})
    units: Mapping[str, Optional[str]]       # unité par série (None = inconnue)
    currency: Optional[str]
    calendar_digest: Optional[str]           # calendrier connu à l'entraînement
    target: str                              # "ventes_observees" (M04) ou "demande"
    provenance: str
    methods: Mapping[str, str]               # méthode dominante par série (modele, repli…, abstention, zero_observe)
    intervals: bool                          # intervalles M04 publiés pour ce run
    forecasts: pd.DataFrame = field(default_factory=pd.DataFrame)   # series_key, date, h, y_pred


@dataclass(frozen=True)
class DecisionContext:
    organization_id: str
    workspace: str
    series_key: str
    t: pd.Timestamp                          # jour de décision (début de journée)
    protection_days: int                     # plus longue durée de protection demandée
    series_unit: Optional[str]
    dataset_version_id: Optional[str]        # version active à t
    calendar_digest: Optional[str]           # calendrier connu à t
    active_run_id: Optional[str]
    monetary: bool = False


def _covering(status: Mapping[int, str], n: int) -> Optional[str]:
    cover = sorted(int(h) for h in status if int(h) >= n)
    return status[cover[0]] if cover else None


def check(b: ForecastBundle, c: DecisionContext) -> Dict[str, Any]:
    codes: List[str] = []
    info: List[str] = []
    t = pd.Timestamp(c.t).normalize()
    if (b.organization_id, b.workspace) != (c.organization_id, c.workspace):
        codes.append("prevision_autre_organisation")
    if c.active_run_id is not None and b.run_id != c.active_run_id:
        codes.append("modele_non_aligne")
    if b.provenance != EMITTED:
        codes.append("prevision_historique_simulee")
    if pd.Timestamp(b.issued_at) >= t:
        codes.append("prevision_emise_apres_decision")
    if (b.dataset_version_id or None) != (c.dataset_version_id or None):
        codes.append("version_donnees_differente")
    if (b.calendar_digest or None) != (c.calendar_digest or None):
        codes.append("calendrier_modifie_depuis_entrainement")
    elapsed = int((t - pd.Timestamp(b.origin).normalize()).days) - 1
    if elapsed > 0:
        codes.append("prevision_perimee")
    need = int(c.protection_days) + max(elapsed, 0)
    horizon = {"necessaire": need, "evalue": int(b.evaluated_horizon), "statut": None}
    if need > int(b.evaluated_horizon):
        codes.append("horizon_non_evalue")
    else:
        st = _covering(b.horizon_status, need)
        horizon["statut"] = st
        if st != EVALUATED:
            codes.append("horizon_non_qualifie")
    unit = b.units.get(c.series_key)
    if unit is None or c.series_unit is None:
        codes.append("unite_prevision_inconnue")
    elif str(unit).strip().lower() != str(c.series_unit).strip().lower():
        codes.append("unite_prevision_incompatible")
    if c.monetary and not b.currency:
        codes.append("devise_inconnue")
    method = b.methods.get(c.series_key)
    if method is None or method == ABSTAIN:
        codes.append("prevision_indisponible")
    elif method == Z1_METHOD:
        info.append("z1_m04")
    elif method != MODEL_METHOD:
        codes.append("prevision_repli_m04")
    info.append("intervalles_m04_non_consommes" if b.intervals else "intervalles_m04_absents")
    if b.target != "demande":
        info.append("cible_ventes_observees")
    codes = sorted(set(codes))
    level = E.C if any(E.CATALOG[k][0] == E.C for k in codes) else E.B if codes else E.A
    return {"version": VERSION, "series_key": c.series_key, "consommable": level != E.C, "level": level,
            "reasons": codes, "informations": sorted(set(info)), "horizon": horizon}


def frame_for(b: ForecastBundle, c: DecisionContext, days: int) -> Optional[pd.Series]:
    """Prévision de la série pour t … t + days − 1, seulement si le contrat est respecté (jamais un 0 inventé)."""
    r = check(b, c)
    if not r["consommable"]:
        return None
    f = b.forecasts[b.forecasts["series_key"] == c.series_key].set_index("date")["y_pred"]
    want = pd.date_range(pd.Timestamp(c.t).normalize(), periods=days)
    f = f.reindex(want)
    return None if f.isna().any() else f
