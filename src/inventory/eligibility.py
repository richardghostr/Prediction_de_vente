"""Niveaux de décision A / B / C et motifs (M05-L03).

Contrat : `docs/module_05/CONTRAT_PROTECTION.md` §6. Qualification centralisée, déterministe, sans FastAPI.

- **C** (abstention ou revue humaine) l'emporte toujours : un seul motif C suffit, quels que soient les autres.
- **B** (simulation conditionnelle) : une hypothèse déclarée ou une information incomplète. Un résultat B ne devient
  jamais A sans que l'utilisateur remplace l'hypothèse par une donnée connue : la décision change alors
  d'entrées, donc d'empreinte.
- **A** : aucune réserve. Il qualifie la *possibilité* d'une recommandation future (L04) ; ce n'est pas la validation
  d'une politique de stock.

Tout motif inconnu du catalogue est traité comme B (jamais ignoré, jamais A). Les motifs purement informatifs sont
publiés à part (`informations`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional

from src.inventory import protection as PR

A, B, C = "A", "B", "C"

# code → (niveau, message, information manquante, action attendue). L'ordre des C donne la priorité du motif
# principal publié (aucun effet sur le niveau : tout C donne C).
CATALOG: Dict[str, tuple] = {
    # --- C : revue humaine prioritaire (contrat M04 → M05 C3)
    "z1_revue_humaine": (C, "Aucune vente sur les 56 derniers jours observés (règle des longues absences de vente). "
                            "Une longue absence de vente "
                            "ne prouve pas l'arrêt du produit.", "décision sur la continuité du produit",
                         "Confirmez si le produit est toujours vendu ; déclarez un stock minimal si oui."),
    "inactivite_indeterminee": (C, "Aucune vente sur la période récente, mais des jours de rupture ou inconnus : "
                                   "l'historique ne permet pas de dire si le produit était inactif ou en rupture.",
                                "demande réelle pendant les jours sans information",
                                "Vérifiez le produit (inactif, en rupture, reprise) et décidez du stock à la main."),
    "reprise_apres_absence": (C, "Ventes reprises après une longue absence : l'historique ne décrit pas la demande "
                                 "actuelle.", "niveau de demande depuis la reprise",
                              "Vérifiez la reprise et décidez du stock à la main."),
    "prevision_nulle_revue_humaine": (C, "La prévision est nulle sur toute la durée de protection.",
                                      "décision sur la continuité du produit",
                                      "Vérifiez si le produit est toujours actif."),
    "unite_incompatible": (C, "Unités incompatibles entre le stock, les commandes ou la prévision.",
                           "unité commune", "Corrigez l'unité ou déclarez la conversion."),
    "releves_contradictoires": (C, "Deux relevés de stock contradictoires au même moment.", "relevé fiable",
                                "Vérifiez et corrigez le relevé de stock."),
    "stock_inconnu": (C, "Stock actuel inconnu.", "relevé de stock daté",
                      "Importez un relevé de stock, ou déclarez un stock pour une simulation conditionnelle."),
    "prevision_indisponible": (C, "Prévision indisponible sur une partie de la durée de protection.",
                               "prévision émise avant la décision", "Relancez la prévision de ce produit."),
    "consommation_inconnue": (C, "Consommation inconnue sur une partie de l'horizon projeté.",
                              "prévision ou scénario de consommation", "Fournissez une prévision ou un scénario."),
    "censure_excessive": (C, "Trop de jours en rupture : les ventes observées sous-estiment la demande.",
                          "demande non censurée", "Vérifiez les ruptures passées ; décidez du stock à la main."),
    "historique_insuffisant": (C, "Historique trop court pour estimer une marge de sécurité fiable.",
                               "historique plus long",
                               "Décidez du stock à la main ou déclarez un scénario."),
    "profil_intermittent_non_qualifie": (C, "Ventes rares ou par grosses commandes : la protection n'est pas "
                                            "étalonnée pour ce profil.", "étalonnage propre au profil",
                                         "Décidez du stock à la main."),
    "etalonnage_heterogene": (C, "Le quantile commun au profil est juste en moyenne, mais trop de produits du profil "
                                 "sont sous-couverts : il ne vaut pas pour ce produit.", "étalonnage propre",
                              "Aucun stock de sécurité chiffré : décision humaine."),
    "couverture_insuffisante": (C, "Le quantile étalonné a été dépassé trop souvent au contrôle.",
                                "quantile fiable", "Aucun stock de sécurité chiffré : décision humaine."),
    "quantile_non_qualifie": (C, "Aucun quantile étalonné et contrôlé pour cette durée de protection.",
                              "quantile étalonné", "Aucun stock de sécurité chiffré : décision humaine."),
    "delai_inconnu": (C, "Délai de réapprovisionnement inconnu.", "délai déclaré ou mesuré",
                      "Déclarez le délai du fournisseur."),
    "convention_delai_inconnue": (C, "Unité du délai non déclarée (jours calendaires ou jours de livraison).",
                                  "convention du délai", "Précisez comment le délai est compté."),
    "calendrier_livraison_incomplet": (C, "Délai compté en jours de livraison sans calendrier de livraison complet.",
                                       "calendrier de livraison", "Déclarez les jours de livraison."),
    "delai_non_entier": (C, "Délai négatif ou non entier.", "délai en jours entiers", "Corrigez le délai."),
    "periode_revision_inconnue": (C, "Révision périodique sans période déclarée.", "période de révision",
                                  "Déclarez la cadence des commandes."),
    # --- C : admissibilité d'une qualification pour une politique (L04) ; jamais produits par `qualify`
    "qualification_absente": (C, "Aucune qualification A/B/C, projection ou protection pour ce calcul.",
                              "qualification de la décision", "Qualifiez la série avant tout calcul de commande."),
    "qualification_alteree": (C, "La qualification ne correspond plus à son empreinte (niveau ou motifs modifiés).",
                              "qualification intègre", "Recalculez la qualification."),
    "qualification_autre_serie": (C, "La qualification, la projection ou la protection porte sur une autre série.",
                                  "qualification de cette série", "Recalculez la qualification de ce produit."),
    "qualification_autre_date": (C, "La qualification a été établie à une autre date de décision.",
                                 "qualification à la date de décision", "Recalculez la qualification à cette date."),
    "qualification_autre_duree": (C, "La protection qualifiée porte sur une autre durée, un autre délai ou un autre "
                                     "niveau de service.", "protection de cette durée",
                                  "Recalculez la protection pour la durée et le niveau de la politique."),
    "qualification_incoherente": (C, "La qualification ne cite pas la projection ou la protection fournies.",
                                  "qualification cohérente", "Recalculez la qualification."),
    "qualification_perimee": (C, "La qualification a été établie avec d'autres seuils.", "qualification à jour",
                              "Recalculez la qualification avec les seuils en vigueur."),
    "parametre_politique_invalide": (C, "Paramètre de politique absent, négatif ou incohérent.",
                                     "paramètre de politique", "Corrigez le paramètre de la politique."),
    "revue_incompatible_avec_la_politique": (C, "Mode de révision incompatible avec la politique (continue pour "
                                                "(s, Q) et (s, S), périodique pour (R, S)).", "mode de révision",
                                             "Choisissez une politique adaptée à votre cadence de commande."),
    "horizon_projection_insuffisant": (C, "La projection ne couvre pas toute la durée utile à la politique.",
                                       "projection plus longue", "Relancez la projection sur un horizon suffisant."),
    # --- C : contraintes fournisseurs (L05) ; jamais produits par `qualify`
    "fournisseur_non_determine": (C, "Plusieurs fournisseurs possibles et aucune règle de choix déclarée.",
                                  "fournisseur retenu", "Indiquez le fournisseur à utiliser pour ce produit."),
    "unite_commande_incompatible": (C, "Unité de commande du fournisseur différente de l'unité de la série : aucune "
                                       "conversion n'est supposée.", "conversion qualifiée",
                                    "Exprimez les contraintes dans l'unité des ventes ou déclarez la conversion."),
    "unite_capacite_incompatible": (C, "Capacité de stockage dans une autre unité que la série.", "capacité dans "
                                       "l'unité des ventes", "Exprimez la capacité dans l'unité des ventes."),
    "contraintes_incompatibles": (C, "Contraintes de commande incompatibles entre elles (aucune quantité ne les "
                                     "respecte toutes).", "contraintes cohérentes",
                                  "Vérifiez minimum, multiple, conditionnement, plafond et capacité."),
    "aucune_quantite_admissible": (C, "Aucune quantité admissible ne respecte toutes les contraintes pour ce besoin.",
                                   "décision humaine", "Choisissez la quantité à la main ou revoyez les contraintes."),
    "quantite_fixe_incompatible": (C, "La quantité fixe Q de la politique ne respecte pas les contraintes du "
                                      "fournisseur ; elle n'est jamais modifiée d'office.", "Q compatible",
                                   "Choisissez une variante ou modifiez Q."),
    "capacite_stockage_depassee": (C, "Les réceptions déjà prévues dépassent la capacité de stockage déclarée, même "
                                      "sans nouvelle commande.", "stock projeté ≤ capacité",
                                   "Décision humaine : décaler une réception ou revoir la capacité."),
    # --- B : conditionnel
    "hypothese_stock_declaree": (B, "Stock déclaré comme hypothèse, non relevé.", "relevé de stock",
                                 "Importez un relevé pour remplacer l'hypothèse."),
    "releve_trop_ancien": (B, "Relevé de stock trop ancien.", "relevé récent", "Importez un relevé récent."),
    "fraicheur_non_qualifiee": (B, "Fraîcheur du relevé non contrôlée.", "seuil de fraîcheur",
                                "Fixez un seuil de fraîcheur."),
    "jours_comblés_depuis_le_releve": (B, "Jours entre le relevé et la décision projetés avec la prévision.",
                                       "relevé récent", "Importez un relevé récent."),
    "heure_releve_supposee": (B, "Moment du relevé supposé (fin de journée).", "moment du relevé",
                              "Indiquez s'il s'agit d'un stock de début ou de fin de journée."),
    "reservations_inconnues": (B, "Réservations inconnues : le disponible n'est pas connu.", "disponible ou réservé",
                               "Importez le stock disponible ou réservé."),
    "disponible_negatif_declare": (B, "Disponible négatif déclaré (réservations supérieures au stock).",
                                   "vérification du relevé", "Vérifiez les réservations."),
    "commandes_ouvertes_non_renseignees": (B, "Commandes ouvertes non renseignées.", "commandes ouvertes",
                                           "Importez vos commandes ouvertes ou déclarez qu'il n'y en a aucune."),
    "reste_a_recevoir_inconnu": (B, "Reste à recevoir inconnu (annulation inconnue).", "reste à recevoir",
                                 "Indiquez la quantité annulée ou reçue."),
    # M05-L10-B : promotion annoncée sur la période de protection, que la prévision utilisée ne prend pas en compte
    "promotion_non_prise_en_compte": (B, "Une promotion annoncée tombe pendant la période couverte par cette commande, "
                                         "mais la prévision ne la prend pas en compte : la quantité suppose des ventes "
                                         "sans promotion.", "effet de la promotion",
                                      "Décidez vous-même de la quantité supplémentaire, ou simulez votre hypothèse."),
    "commande_en_retard_date_inconnue": (B, "Commande en retard sans nouvelle date.", "date de réception",
                                         "Indiquez la nouvelle date prévue."),
    "date_reception_inconnue": (B, "Date de réception prévue inconnue.", "date de réception",
                                "Indiquez la date prévue."),
    "livraison_jour_interdit_date_incertaine": (B, "Réception prévue un jour de livraison fermé.", "date réelle",
                                                "Corrigez la date ou déclarez une règle de report."),
    "livraison_jour_interdit_sans_jour_ouvert": (B, "Aucun jour de livraison ouvert après la date prévue.",
                                                 "calendrier de livraison", "Complétez le calendrier."),
    "calendrier_livraison_inconnu": (B, "Jour de livraison inconnu (ni ouvert ni fermé).", "calendrier de livraison",
                                     "Déclarez les jours de livraison."),
    "calendrier_ouverture_inconnu": (B, "Jour d'ouverture inconnu dans la projection.", "calendrier d'ouverture",
                                     "Déclarez les jours d'ouverture."),
    "arrivee_jour_livraison_ferme": (B, "La livraison tomberait un jour de livraison fermé.", "date d'arrivée",
                                     "Ajustez le délai ou le calendrier."),
    "ordre_intrajournalier_conditionnel": (B, "Ordre des ventes et des réceptions dans la journée non déclaré.",
                                           "ordre intrajournalier", "Indiquez si les livraisons arrivent avant "
                                                                    "l'ouverture."),
    "delai_hypothese": (B, "Délai saisi comme hypothèse.", "délai déclaré ou mesuré", "Confirmez le délai."),
    "scenarios_delai_declares": (B, "Délais en scénarios déclarés.", "délais mesurés",
                                 "Importez vos réceptions pour mesurer les délais."),
    "horizon_non_evalue": (B, "Durée de protection au-delà de l'horizon évalué de la prévision.", "horizon évalué",
                           "Résultat conditionnel : à vérifier."),
    "etalonnage_commun_seulement": (B, "Seul un étalonnage commun à tous les produits est qualifié.",
                                    "étalonnage par profil", "Résultat conditionnel."),
    "couverture_excessive": (B, "Le quantile a été dépassé moins souvent que prévu : protection probablement "
                                "excessive.", "quantile ajusté", "Résultat conditionnel."),
    "historique_court_ML45": (B, "Historique de moins de 6 mois : prévision peu fiable.", "historique plus long",
                              "Résultat conditionnel."),
    "saisonnier_tendance_ML46": (B, "Profil saisonnier avec tendance : prévision non validée.",
                                 "validation du profil", "Résultat conditionnel."),
    "profil_intermittent_REEL_BIAIS": (B, "Profil intermittent : sous-prévision possible.",
                                       "validation propre à ce profil", "Résultat conditionnel."),
    "nature_prevision_centrale_inconnue": (B, "Nature de la prévision centrale (moyenne ou médiane) inconnue : "
                                              "stock de sécurité non défini.", "nature de la prévision",
                                           "Résultat conditionnel."),
    "stock_securite_negatif": (B, "Le quantile est inférieur à la prévision centrale.", "vérification",
                               "Résultat conditionnel."),
    "melange_delais_non_controle": (B, "Délai variable : chaque durée est étalonnée, mais le mélange n'a pas de "
                                       "contrôle propre.", "contrôle du mélange", "Résultat conditionnel."),
    "changement_de_regime_recent": (B, "Niveau des ventes récent très différent de l'année écoulée : l'étalonnage "
                                       "historique peut ne plus représenter la demande.", "régime stable",
                                    "Résultat conditionnel ; vérifier la cause (hausse, baisse, événement)."),
    "attente_clients_hors_mode": (B, "Commandes clients en attente déclarées alors que l'espace est en ventes perdues.",
                                  "mode de gestion des manques", "Vérifiez le relevé ou le mode (ventes perdues / "
                                                                 "commandes en attente)."),
    "censure_partielle": (B, "Quelques jours en rupture : fenêtres censurées exclues de l'étalonnage.",
                          "demande non censurée", "Résultat conditionnel."),
    "delais_observes_insuffisants": (B, "Trop peu de délais observés pour une distribution : délai déclaré utilisé.",
                                     "réceptions", "Résultat conditionnel."),
    # --- B : contraintes fournisseurs (L05)
    "contraintes_fournisseur_inconnues": (B, "Contraintes du fournisseur inconnues (minimum, multiple, conditionnement "
                                             "ou plafond) : quantité non commandable telle quelle.",
                                          "contraintes de commande", "Importez les contraintes ou déclarez qu'il "
                                                                     "n'y en a pas."),
    "capacite_non_verifiable": (B, "Capacité de stockage déclarée mais stock à l'arrivée non projeté.",
                                "projection jusqu'à l'arrivée", "Résultat conditionnel."),
    "frequence_commande_differente": (B, "Fréquence de commande du fournisseur différente de la révision de la "
                                         "politique.", "fréquence cohérente", "Alignez la politique sur le "
                                                                              "fournisseur."),
    "livraison_fournisseur_fermee": (B, "Réception prévue un jour fermé du calendrier du fournisseur.",
                                     "date de livraison", "Vérifiez la date avec le fournisseur."),
    "quantite_plafonnee_deficit": (B, "Le plafond ou la capacité empêche d'atteindre le besoin : déficit publié.",
                                   "décision sur le déficit", "Résultat conditionnel."),
    "regle_arrondi_non_applicable": (B, "La règle d'arrondi déclarée n'a pas de quantité admissible : l'autre sens "
                                        "est publié.", "règle d'arrondi", "Résultat conditionnel."),
    # --- quantités exécutables (L08-A-BIS, STK-14)
    "pas_de_commande_inconnu": (B, "Besoin non entier et nature de l'unité inconnue (pas de pas fournisseur) : "
                                   "quantité non exécutable telle quelle.", "nature de l'unité ou pas de commande",
                                "Indiquez si le produit se commande à l'unité ou au poids, et le pas du fournisseur."),
    "pas_incompatible_unite": (C, "Pas de commande fractionnaire pour une unité déclarée dénombrable.",
                               "pas de commande cohérent", "Corrigez le pas du fournisseur ou la nature de l'unité."),
    # --- contrat M04 → M05 (L08-A-BIS, STK-20, `forecast_contract`)
    "prevision_autre_organisation": (C, "La prévision appartient à une autre organisation ou à un autre espace.",
                                     "prévision de cet espace", "Aucune décision : relancez la prévision de l'espace."),
    "modele_non_aligne": (C, "La prévision ne vient pas du modèle actif de l'espace.", "prévision du modèle actif",
                          "Relancez la prévision avec le modèle actif."),
    "prevision_historique_simulee": (C, "Prévision reconstituée pour l'étalonnage : elle ne sert jamais une "
                                        "décision.", "prévision réellement émise", "Émettez une prévision."),
    "prevision_emise_apres_decision": (C, "Prévision émise après le moment de la décision : elle utiliserait une "
                                          "information inconnue à ce moment.", "prévision émise avant la décision",
                                       "Utilisez la prévision émise la veille."),
    "unite_prevision_inconnue": (C, "Unité de la prévision ou de la série inconnue : aucune compatibilité supposée.",
                                 "unité déclarée", "Déclarez l'unité des ventes de ce produit."),
    "unite_prevision_incompatible": (C, "La prévision n'est pas dans l'unité de la série.", "unité commune",
                                     "Corrigez l'unité ou déclarez la conversion."),
    "etalonnage_historique_indisponible": (C, "Le modèle actif ne permet pas de reconstituer honnêtement ses "
                                              "prévisions passées : protection non étalonnable.",
                                           "modèle reconstituable ou historique de prévisions émises",
                                           "Décision humaine ; voir le contrat M04 → M05."),
    "version_donnees_differente": (B, "Les données ont changé depuis l'entraînement du modèle.",
                                   "modèle entraîné sur la version active", "Relancez l'entraînement."),
    "calendrier_modifie_depuis_entrainement": (B, "Le calendrier d'activité a changé depuis l'entraînement.",
                                               "modèle à jour du calendrier", "Relancez l'entraînement."),
    "prevision_perimee": (B, "La prévision a été émise avant la veille de la décision.", "prévision de la veille",
                          "Relancez la prévision."),
    "horizon_non_qualifie": (B, "Horizon couvert mais non qualifié par la mesure du modèle.", "horizon qualifié",
                             "Résultat conditionnel."),
    "devise_inconnue": (B, "Devise inconnue pour un calcul monétaire.", "devise déclarée", "Déclarez la devise."),
    "prevision_repli_m04": (B, "La prévision de ce produit vient d'un repli (historique ou autres magasins), pas du "
                               "modèle.", "historique propre suffisant", "Résultat conditionnel."),
}
# Informations publiées sans effet sur le niveau
INFO = {"intervalles_m04_absents", "intervalles_m04_non_consommes", "cible_ventes_observees", "z1_m04",
        "censure_isolee", "prevision_emise_apres_decision_ecartee", "physique_inconnu",
        "consommation_jour_ferme_ignoree",
        "report_jour_ouvert_suivant", "ordre_intrajournalier_receptions_avant_ventes",
        "ordre_intrajournalier_ventes_avant_receptions", "ordre_ventes_avant_receptions_le_jour_d_arrivee"}
# hypothèses L02 → motifs L03
ASSUMPTION_CODES = {"moment_releve_suppose_fin_de_journee": "heure_releve_supposee",
                    "projection_conditionnelle_deux_ordres": "ordre_intrajournalier_conditionnel"}
PRIORITY = [k for k, v in CATALOG.items() if v[0] == C] + [k for k, v in CATALOG.items() if v[0] == B]
INTERMITTENT = {"intermittent", "sporadique_volumineux"}


@dataclass
class Decision:
    series_key: str
    level: str
    primary: Optional[str]
    reasons: List[Dict[str, str]]
    informations: List[str]
    digest: str
    inputs: Dict[str, Any] = field(default_factory=dict)


def _reason(code: str) -> Dict[str, str]:
    lvl, msg, missing, action = CATALOG.get(code, (B, f"Motif non catalogué : {code}.", "", "Résultat conditionnel."))
    return {"code": code, "level": lvl, "message": msg, "missing": missing, "action": action}


def qualify(series_key: str, *, projection_row: Optional[Mapping[str, Any]],
            projection_pins: Optional[Mapping[str, Any]], protection: Optional[Mapping[str, Any]],
            history: Optional[Mapping[str, Any]], profile_classes: Optional[Mapping[str, str]],
            open_orders_known: bool, horizon_evaluated: Optional[int],
            thresholds: PR.Thresholds = PR.Thresholds()) -> Decision:
    """Niveau A/B/C d'une série à la décision `t` (commune à la projection et à la protection).

    `projection_row` : ligne `Projection.series` de L02 (projetée avec `max_age_days = thresholds.freshness_days`) ;
    `protection` : résultat de `protection.protect` ; `history` : `protection.history_flags` ; `profile_classes` :
    classes M04 (`profile.profile_series(...)["classes"]`) à `t` ; `open_orders_known` : commandes ouvertes importées
    ou déclarées nulles ; `horizon_evaluated` : plus grand horizon mesuré de la prévision (jours)."""
    th = thresholds
    codes: List[str] = []
    info: List[str] = []

    # --- projection L02
    if projection_row is None:
        codes.append("stock_inconnu")
    else:
        rr = list(projection_row.get("reasons") or [])
        if "hypothese_stock_declaree" in rr:          # l'hypothèse déclarée remplace le stock inconnu : B, pas C
            rr = [c for c in rr if c not in ("stock_inconnu", "releves_contradictoires")]
        for c in rr:
            (info if c in INFO else codes).append(c)
        for a in list(projection_row.get("assumptions") or []):
            if a in ASSUMPTION_CODES:
                codes.append(ASSUMPTION_CODES[a])
            else:
                info.append(a)
        age = projection_row.get("age_days")
        if age is not None and age == age and float(age) > th.freshness_days:
            codes.append("releve_trop_ancien")
    if not open_orders_known:
        codes.append("commandes_ouvertes_non_renseignees")

    # --- historique et profil (contrat M04 → M05 : C2, C3, C11)
    h = history or {}
    if h.get("z1"):
        codes.append("z1_revue_humaine")
    if h.get("reprise"):
        codes.append("reprise_apres_absence")
    if h.get("inactivity_undetermined"):
        codes.append("inactivite_indeterminee")             # STK-16 : jamais un zéro observé inventé
    if h.get("regime_change"):
        codes.append("changement_de_regime_recent")        # R1b (D-M05-50) : dégradation explicite, jamais un A
    share = h.get("censored_share")
    if share is not None and share > th.censored_share_max:
        codes.append("censure_excessive")
    elif share:
        if th.censure_rule == "qualite_fenetres" and share <= th.censure_alt_share and \
                not h.get("censored_recent") and int(h.get("censored_max_run") or 0) < th.censure_alt_run:
            info.append("censure_isolee")                    # R15 (PROTOCOLE_L08_A §6) : variante, jamais le défaut
        else:
            codes.append("censure_partielle")
    cl = profile_classes or {}
    if cl.get("historique") == "insuffisant" or not h:
        codes.append("historique_insuffisant")
    elif h.get("age_days", 0) < th.short_history_days:
        codes.append("historique_court_ML45")
    if cl.get("saisonnalite_annuelle") == "presente" and cl.get("tendance") in ("hausse", "baisse"):
        codes.append("saisonnier_tendance_ML46")

    # --- protection
    p = protection or {}
    pcodes = list(p.get("reasons") or [])
    codes += pcodes
    if not p:
        codes.append("quantile_non_qualifie")
    elif not p.get("operational"):
        if not ({"prevision_indisponible", "prevision_nulle_revue_humaine", "delai_inconnu",
                 "convention_delai_inconnue", "calendrier_livraison_incomplet", "delai_non_entier",
                 "periode_revision_inconnue"} & set(pcodes)):
            codes.append("quantile_non_qualifie")
    if cl.get("demande") in INTERMITTENT:
        codes.append("profil_intermittent_REEL_BIAIS" if p.get("operational") and p.get("scope") in
                     (PR.SCOPE_SERIES, PR.SCOPE_GROUP) else "profil_intermittent_non_qualifie")
    durations = [int(k) for k in (p.get("durations") or {})]
    if durations and (horizon_evaluated is None or max(durations) > int(horizon_evaluated)):
        codes.append("horizon_non_evalue")

    uniq = sorted(set(codes), key=lambda c: (PRIORITY.index(c) if c in PRIORITY else len(PRIORITY), c))
    reasons = [_reason(c) for c in uniq]
    level = C if any(r["level"] == C for r in reasons) else B if reasons else A
    inputs = {"projection_pins_digest": (projection_pins or {}).get("digest"),
              "projection_row": {k: projection_row.get(k) for k in sorted(projection_row)} if projection_row else None,
              "protection_digest": p.get("digest"), "history": dict(h), "profile_classes": dict(cl),
              "open_orders_known": bool(open_orders_known), "horizon_evaluated": horizon_evaluated,
              "thresholds_digest": th.digest()}
    return Decision(series_key, level, reasons[0]["code"] if reasons else None, reasons, sorted(set(info)),
                    PR.digest({"series_key": series_key, "inputs": inputs, "level": level, "codes": uniq}), inputs)


def shares(decisions: Iterable[Decision]) -> Dict[str, Any]:
    d = list(decisions)
    n = len(d)
    out = {lvl: sum(x.level == lvl for x in d) for lvl in (A, B, C)}
    primary: Dict[str, int] = {}
    for x in d:
        if x.primary:
            primary[x.primary] = primary.get(x.primary, 0) + 1
    return {"n": n, "counts": out, "shares": {k: (v / n if n else None) for k, v in out.items()},
            "primary_reasons": dict(sorted(primary.items(), key=lambda kv: -kv[1]))}
