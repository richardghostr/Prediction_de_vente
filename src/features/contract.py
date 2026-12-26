"""Contrat versionné des caractéristiques du modèle global (`src/models/global_gbm.py`) — M04-L04.

Chaque caractéristique est décrite par : nom (motif `{c}` pour une variable connue d'avance, `{event}` pour un
drapeau de calendrier), définition, type, provenance, disponibilité à l'origine o et traitement des absences.
Le contrat est la liste POSITIVE des colonnes admises : `check_columns` refuse toute colonne non décrite, et les tests
vérifient que le modèle produit exactement des colonnes du contrat.

Notation : o = origine (dernier jour connu), t = o + h le jour prévu, h = 1 … H. « Observé » = jour dont la cible est
admissible pour l'apprentissage (masque L01) ; un jour inconnu, fermé, en rupture, invalide ou exclu par la politique est
NaN, jamais une vente nulle.

Version 1 : caractéristiques des modèles entraînés avant L04 (relues telles quelles, `feature_version` absent).
Version 2 (L04) : agrégats rapportés aux jours observés (ML-21) ; dénominateur nul → NaN, jamais un epsilon (ML-22) ;
lags hebdomadaires et profils de jour de semaine bornés à l'origine pour tout h (ML-20, ML-04) ; identifiants lus dans
les colonnes (ML-23) ; promotions passées inconnues laissées NaN.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List

CONTRACT_VERSION = 2

# provenances
SERIE = "historique de la série"
PRODUIT = "agrégat produit (tous magasins de l'espace)"
MAGASIN = "agrégat magasin (toutes séries du magasin)"
ESPACE = "agrégat de l'espace (toutes séries)"
CALENDRIER = "calendrier"
PLAN = "variable planifiable (plan disponible à l'origine)"
REPORT = "variable reportée (valeur à l'origine)"
IDENT = "identifiant"
CONCEPTION = "conception (horizon)"

# disponibilités
PASSE = "jours ≤ o"
CONNU = "connu d'avance (calendrier du jour t)"
PLANIFIE = "plan dont known_since ≤ o ; sans plan : 0 déclaré (scénario sans_plan)"
ORIGINE = "valeur au jour o"

NAN_OBS = "NaN si aucun jour observé dans la fenêtre"
NAN_DEN = "NaN si le dénominateur est nul ou indéfini (jamais d'epsilon)"


@dataclass(frozen=True)
class FeatureDef:
    name: str
    definition: str
    dtype: str
    provenance: str
    availability: str
    missing: str


def _f(name, definition, provenance, availability, missing, dtype="float32") -> FeatureDef:
    return FeatureDef(name, definition, dtype, provenance, availability, missing)


FEATURES: List[FeatureDef] = [
    *[_f(f"l{k}", f"vente du jour o − {k}", SERIE, PASSE, "NaN si le jour n'est pas observé") for k in range(7)],
    *[_f(f"m{w}", f"moyenne des ventes observées sur [o − {w - 1}, o]", SERIE, PASSE, NAN_OBS)
      for w in (7, 14, 28, 56, 112, 364)],
    _f("sd28", "écart-type (population) des ventes observées sur 28 jours", SERIE, PASSE, NAN_OBS),
    _f("zero28", "part des jours observés à vente nulle sur 28 jours", SERIE, PASSE, NAN_OBS),
    _f("trend", "m7 / m56", SERIE, PASSE, NAN_DEN),
    _f("nz_mean56", "moyenne des ventes des jours vendus sur 56 jours (m56 / part des jours vendus)", SERIE, PASSE,
       "NaN si aucun jour vendu ou observé"),
    _f("share_prod", "m28 / prod_m28 (poids de la série dans son produit)", SERIE, PASSE, NAN_DEN),
    _f("since_sale", "jours depuis la dernière vente (plafond 400)", SERIE, PASSE,
       "400 si aucune vente depuis le début des données"),
    _f("age", "nombre de jours observés jusqu'à o", SERIE, PASSE, "0 si aucun"),
    _f("prod_m28", "vente moyenne par série-jour observée du produit sur 28 jours", PRODUIT, PASSE, NAN_OBS),
    _f("store_m28", "vente moyenne par série-jour observée du magasin sur 28 jours", MAGASIN, PASSE, NAN_OBS),
    _f("prod_trend", "niveau du produit sur 7 jours / sur 28 jours (par série-jour observée)", PRODUIT, PASSE, NAN_DEN),
    _f("store", "code du magasin appris à l'entraînement", IDENT, PASSE, "−1 si magasin inconnu", "code (float32), catégoriel si ≤ 200 magasins"),
    _f("product", "code du produit appris à l'entraînement", IDENT, PASSE, "−1 si produit inconnu", "code (float32), catégoriel si ≤ 200 produits"),
    _f("price_o_rel", "prix au jour o / médiane des prix connus sur [o − 55, o]", REPORT, ORIGINE,
       "NaN sans prix connu ; " + NAN_DEN),
    _f("{c}_hist28", "moyenne de la variable sur [o − 27, o] (jours renseignés)", SERIE, PASSE, NAN_OBS),
    _f("{c}_next", "somme de la variable sur [o + 1, o + H]", PLAN, PLANIFIE, "NaN si tous les jours sont inconnus"),
    _f("h", "horizon h = t − o", CONCEPTION, CONNU, "jamais absent"),
    *[_f(f"wd{k}", f"vente du même jour de semaine que t, {k}e semaine observable avant o "
                   "(jour t − 7·(⌈h/7⌉ + {k} − 1) ≤ o)".replace("{k}", str(k)), SERIE, PASSE,
         "NaN si le jour n'est pas observé") for k in (1, 2, 3, 4, 8)],
    _f("wd_mean4", "moyenne de wd1 … wd4 renseignés", SERIE, PASSE, "NaN si aucun"),
    _f("store_dow_ratio", "profil de jour de semaine du magasin : moyenne par série-jour observée des 8 mêmes jours "
       "de semaine que t observables avant o, rapportée à store_m28", MAGASIN, PASSE, NAN_DEN),
    _f("tot_dow_ratio", "même profil pour l'espace, rapporté à sa moyenne par série-jour observée sur 56 jours",
       ESPACE, PASSE, NAN_DEN),
    _f("dow", "jour de semaine de t", CALENDRIER, CONNU, "jamais absent"),
    _f("dom", "jour du mois de t", CALENDRIER, CONNU, "jamais absent"),
    _f("month", "mois de t", CALENDRIER, CONNU, "jamais absent"),
    _f("month_end", "t est le dernier jour du mois", CALENDRIER, CONNU, "jamais absent"),
    _f("{event}", "drapeau férié ou événement du jour t (calendar_events)", CALENDRIER, CONNU, "jamais absent"),
    _f("ly7", "moyenne des ventes observées sur [t − 367, t − 361]", SERIE, PASSE, NAN_OBS),
    _f("ly28", "moyenne des ventes observées sur [t − 378, t − 351]", SERIE, PASSE, NAN_OBS),
    _f("ly_o28", "moyenne des ventes observées sur [o − 391, o − 364]", SERIE, PASSE, NAN_OBS),
    _f("ly_ratio_tot", "évolution de l'espace l'an dernier entre l'origine et t (par série-jour observée, bornée "
       "à [0,1 ; 10])", ESPACE, PASSE, NAN_DEN),
    _f("ly_ratio_store", "même évolution pour le magasin", MAGASIN, PASSE, NAN_DEN),
    _f("{c}_t", "valeur de la variable planifiable au jour t", PLAN, PLANIFIE, "NaN si inconnue"),
    _f("price_t_rel", "prix au jour t / prix au jour o (modèles antérieurs à L02 seulement)", PLAN, PLANIFIE,
       NAN_DEN),
    _f("level", "niveau récent de la série (m56, sinon m28, m7), plancher 0,1 : mise à l'échelle", SERIE, PASSE,
       "1 si aucun niveau connu"),
]

_BY_NAME = {f.name: f for f in FEATURES}


def _pattern(name: str) -> re.Pattern:
    return re.compile("^" + re.escape(name).replace(r"\{c\}", r"(.+)").replace(r"\{event\}", r"(.+)") + "$")


_PATTERNS = [(_pattern(f.name), f) for f in FEATURES if "{" in f.name]


def lookup(column: str, events: Iterable[str] = (), covariates: Iterable[str] = ()) -> FeatureDef:
    """Définition d'une colonne produite ; KeyError si elle n'est pas dans le contrat."""
    if column in _BY_NAME:
        return _BY_NAME[column]
    if column in set(events):
        return _BY_NAME["{event}"]
    for pat, f in _PATTERNS:
        m = pat.match(column)
        if m and f.name != "{event}" and m.group(1) in set(covariates):
            return f
    raise KeyError(f"caractéristique hors contrat : {column}")


def check_columns(columns: Iterable[str], events: Iterable[str] = (), covariates: Iterable[str] = ()) -> None:
    unknown = []
    for c in columns:
        try:
            lookup(c, events, covariates)
        except KeyError:
            unknown.append(c)
    if unknown:
        raise ValueError(f"caractéristiques hors contrat : {unknown}")


def document() -> Dict:
    return {"version": CONTRACT_VERSION, "features": [asdict(f) for f in FEATURES]}


def fingerprint() -> str:
    return hashlib.sha256(json.dumps(document(), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def markdown() -> str:
    """Document lisible du contrat (`docs/module_04/CONTRAT_CARACTERISTIQUES.md`, contrôlé par les tests)."""
    head = [
        "# Module 04 — Contrat des caractéristiques du modèle global",
        "",
        f"Version **{CONTRACT_VERSION}** — empreinte SHA-256 `{fingerprint()}`.",
        "",
        "Document généré depuis `src/features/contract.py` (`contract.markdown()`) ; un test vérifie qu'il est à jour.",
        "o = origine (dernier jour connu), t = o + h le jour prévu. « Observé » = jour admissible pour l'apprentissage",
        "(masque L01) : un jour inconnu, fermé, en rupture, invalide ou exclu n'est jamais une vente nulle.",
        "`{c}` = variable connue d'avance de la configuration (ex. `on_promo`) ; `{event}` = drapeau de calendrier.",
        "Les modèles entraînés avant L04 gardent la version 1 (même noms ; agrégats et ratios d'avant L04).",
        "",
        "| Nom | Définition | Type | Provenance | Disponibilité | Absence |",
        "|---|---|---|---|---|---|",
    ]
    rows = [f"| `{f.name}` | {f.definition} | {f.dtype} | {f.provenance} | {f.availability} | {f.missing} |"
            for f in FEATURES]
    return "\n".join(head + rows) + "\n"
