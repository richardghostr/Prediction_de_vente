"""Valeurs manquantes et statut des jours (ING-08).

Statut de chaque jour publié (`day_status`) :
- `observed` : au moins une vente lue ce jour-là ;
- `explicit_zero` : le fichier dit 0 pour ce jour (un zéro écrit reste un zéro) ;
- `unknown` : jour absent du fichier (politique par défaut depuis L04 : rien n'est inventé) ;
- `imputed` : jour absent compté comme 0 — uniquement si l'espace avait choisi cette politique avant L04
  (configuration historique conservée, jamais appliquée rétroactivement) ou si l'utilisateur la choisit ;
- `closed` : jour de fermeture confirmé par l'utilisateur (pas de demande) ;
- `stockout` : stock nul le soir (la vente n'est qu'une borne basse de la demande) ;
- `invalid` : une ligne du jour est en quarantaine ou rejetée : la quantité du jour est inconnue.

Correspondance avec le contrat (`ObservationStatus`) : unknown → missing, imputed → imputed, les autres
à l'identique. Les marqueurs NA, NULL, N/A, None, - sont des valeurs manquantes dans une colonne de
mesure, mais des identifiants valides dans une colonne d'identifiants (cf. identifiers).
"""
from __future__ import annotations

OBSERVED, EXPLICIT_ZERO, UNKNOWN, IMPUTED = "observed", "explicit_zero", "unknown", "imputed"
CLOSED, STOCKOUT, INVALID = "closed", "stockout", "invalid"
DAY_STATUSES = (OBSERVED, EXPLICIT_ZERO, UNKNOWN, IMPUTED, CLOSED, STOCKOUT, INVALID)
CONTRACT_STATUS = {UNKNOWN: "missing"}
MEASURE_MARKERS = frozenset({"", "na", "n/a", "null", "none", "-", "nan", "#n/a", "nil"})
