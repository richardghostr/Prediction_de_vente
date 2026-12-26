"""Registre des défauts ML connus (module 04, lot L00).

Même mécanique que `tests/module03/m03_defects.py` : un test qui exprime le comportement *attendu* d'un
défaut encore présent est marqué `known_defect("ML-XX", "précision")`, un `xfail` **strict** limité aux
`AssertionError`.

- défaut présent : l'assertion échoue → XFAIL ;
- défaut disparu : XPASS(strict) → échec de la suite, qui oblige à retirer le marqueur et à passer le défaut
  dans `RESOLVED_DEFECTS` avec mise à jour de `docs/module_04/REGISTRE_DEFAUTS_ML.md` dans le même commit ;
- autre panne (autre exception) : échec normal, jamais masqué.

`preuve` indique comment le défaut est démontré : « test » (xfail strict de `test_m04_l00_defects.py`),
« banc » (mesure différentielle de `tests/performance/benchmark_m04_reference.py`) ou « code » (lecture du
code et de la configuration, citée ligne à ligne dans le registre documentaire).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pytest


@dataclass(frozen=True)
class KnownDefect:
    ident: str
    severity: str          # P0 … P3
    title: str
    cause: str             # cause dans le code audité (main 3b1f1b7)
    proof: str             # test | banc | code
    removal: str           # condition de retrait
    lot: str               # lot responsable


KNOWN_DEFECTS: Dict[str, KnownDefect] = {d.ident: d for d in (
    # M04-L11 : constatés par la validation finale (jeu scellé, ouverture unique, e898445) ; preuve = banc
    # benchmark/l11_validation_finale.json. Toute correction exige un NOUVEAU jeu final (D-M04-80).
    KnownDefect("ML-45", "P1", "Intervalles en abstention sur historique court (critère 5 non satisfait)",
                "entreprise « court » (160 jours) : une seule origine dans le bloc d'étalonnage (112 lignes), la "
                "méthode L09 exige 2 origines ; tous les niveaux sont null", "banc",
                "étalonnage qualifié sur historique court, ou règle de validation dédiée décidée par le "
                "propriétaire, puis nouveau jeu final", "après M04 (plan de correction RAPPORT_L11 §9)"),
    KnownDefect("ML-46", "P2", "Profil saison_tendance au-delà de 1,05 × la meilleure baseline (critère 2)",
                "entreprise « long » : weekly_WAPE M04 0,0832 contre weekday_mean 0,0790 (ratio 1,053), aucune "
                "baseline retenue sur la validation, donc aucun repli", "banc",
                "profil ≤ 1,05 × meilleure baseline sur un nouveau jeu final", "après M04 (RAPPORT_L11 §9)"),
    # Consolidation complémentaire K5 : constaté sur données réelles (Online Retail II, journal 318), xfail
    # stricts de test_m04_k5_closed_days.py.
    # Reformulé par la consolidation métier (PROTOCOLE_CONSOLIDATION_METIER.md §1.4) : l'absence de transactions
    # n'est pas une preuve de fermeture ; le défaut porte sur une fermeture CONFIRMÉE.
    KnownDefect("ML-55", "P2", "Fermeture hebdomadaire d'un magasin prévue comme un jour ouvert ; semaine "
                "jamais mesurable", "aucun calendrier d'activité : une fermeture confirmée (statut « closed » du "
                "module 03, ou déclarée) est vide comme un jour inconnu ; les modèles la prévoient comme un jour "
                "ouvert (sur Online Retail II, 14,2 % du volume prévu par M04 tombe sur des samedis sans facture, "
                "jours inconnus) et `uncertainty.weekly` n'y trouve aucune semaine de 7 jours connus", "test",
                "fermeture confirmée et connue à l'origine prévue à 0 avec un motif ; semaine dont seuls les jours "
                "fermés confirmés sont sans valeur mesurable ; jour inconnu jamais transformé en fermeture",
                "consolidation métier, lot A"),
)}


# M04-L01 : défauts résolus (preuves : tests/module04/test_m04_l01_target.py, devenus non-régressions).
RESOLVED_DEFECTS: Dict[str, KnownDefect] = {d.ident: d for d in (
    # Consolidation complémentaire K2 : constaté par le banc semaine par semaine (32501 + tirage),
    # xfail strict au 46ae8b0 ; H-K2b adoptée (ajustement et vérification), réussi ensuite.
    KnownDefect("ML-54", "P2", "Règle de biais de la surveillance déclenchée par le bruit sur faibles volumes",
                "écart fixe de 10 % sur 4 semaines quel que soit le volume : ventes intermittentes stables en "
                "alerte dans 171 et 114 tirages sur 200 (4 et 30 séries)", "test",
                "seuil de biais qualifié par la dispersion des semaines de référence, adopté selon le protocole "
                "complémentaire §3-bis", "consolidation complémentaire K2"),
    # Mission du 26/12/2026 (parité des unités) : constaté à l'audit du chemin normal (9550847), xfail strict
    # au 9b5b9f2, réussi ensuite (unités de la version portées par le modèle, `units.key_map`).
    KnownDefect("ML-53", "P2", "Règle d'unité du repli « même produit » absente du chemin normal (validation et "
                "production)", "fb.resolve ne lit l'unité que dans une colonne `unit` de l'historique ; ni le "
                "backtest ni predict.forecast (qui retire `unit` avant le modèle) ne la transmettent : la "
                "correction ML-49 ne s'appliquait qu'aux appels directs", "test",
                "unités de la version portées par le modèle (make_model) et transmises au repli ; même prévision "
                "ou même abstention, même motif, sur les deux chemins", "parité des unités"),
    # M04-L14 : constaté à l'audit de résilience du journal (107291d), xfail strict au 35fa2cd, réussi ensuite.
    KnownDefect("ML-52", "P3", "Métadonnée d'émission illisible ou d'un autre schéma ignorée sans être comptée",
                "journal.issues saute un JSON illisible ou de schéma inconnu ; journal_weeks ne compte que les "
                "réels illisibles : `journal_unreadable` reste à 0", "test",
                "toute émission illisible comptée dans `unreadable` et publiée", "L14"),
    # M04-L13 : constatés à l'audit de la surveillance (3b5319f), xfail stricts au ec9adc7, réussis ensuite.
    KnownDefect("ML-50", "P2", "Prévision passée reconstruite avec des données corrigées après coup",
                "tracking.track rejoue le modèle sur le panel ACTUEL ; aucune prévision émise n'est conservée : une "
                "vente corrigée avant l'origine change la « prévision » comparée au réel", "test",
                "semaine d'une origine émise lue dans un journal immuable des prévisions émises, réels initiaux et "
                "corrigés distingués ; rejeu marqué comme tel", "L13"),
    KnownDefect("ML-51", "P2", "Règle d'alerte du suivi appliquée sur des effectifs insuffisants ou indéfinis",
                "tracking.status lit une semaine sans vente (WAPE indéfinie, NaN) comme une mesure et déclenche "
                "l'alerte de couverture du stock conseillé sur quelques valeurs (n_min(0,9) = 50 non contrôlé)",
                "test", "semaines indéfinies exclues et comptées ; alerte de couverture seulement si l'effectif "
                "atteint n_min(0,9), sinon « non évalué » avec motif", "L13"),
    # M04-L12 : constaté à l'audit de fallback.py (démarrage à froid), xfail strict au 8e250c1, réussi ensuite.
    KnownDefect("ML-49", "P2", "Repli « même produit, autres magasins » sans contrôle des unités",
                "fallback.resolve prend la médiane des niveaux récents du même produit dans tous les autres "
                "magasins, quelle que soit leur unité (kg, pièce) ; unité inconnue empruntée à une unité déclarée",
                "test", "emprunt limité aux séries de même unité déclarée ; unité inconnue → abstention motivée "
                "quand l'espace déclare des unités ; espace sans unités inchangé", "L12"),
    # M04-L11-BIS : constatés à l'audit (68266a0), xfail stricts au 71e5252, réussis ensuite.
    KnownDefect("ML-47", "P3", "Statut d'étalonnage « évalué » alors qu'aucun niveau n'est disponible",
                "train.calibration_tables pose status « évalué » dès qu'un bloc existe ; une seule origine → tous "
                "les niveaux null ; la fiche explicative reprend ce statut", "test",
                "statut dérivé des niveaux réellement étalonnés, motif publié", "L11-BIS"),
    KnownDefect("ML-48", "P3", "Pinball du runner calculée sur des lignes différentes selon le niveau",
                "runner_m04_l11.interval_summary : population contrôlée sur le seul niveau 0,1, chaque niveau "
                "ensuite moyenné sur ses propres lignes finies ; effectifs par niveau non publiés", "test",
                "pinball publiée seulement si les 3 niveaux des 2 moteurs sont finis sur les mêmes lignes ; "
                "effectifs par niveau publiés", "L11-BIS"),
    # M04-L10 : ML-44 constaté en recette navigateur (page Fiabilité), xfail strict au 8254ef4, réussi ensuite.
    KnownDefect("ML-44", "P3", "Deux gains contradictoires face à la méthode « de bon sens » sur la page Fiabilité",
                "explain.performance calcule le gain sur la WAPE hebdomadaire (44 %) ; la lecture simple existante "
                "sur la WAPE jour (34 %) ; même libellé, chiffres différents", "test",
                "gain jour par jour aligné sur la lecture simple, gain hebdomadaire publié à part et nommé", "L10"),
    # M04-L10 : ML-41 constaté par lecture du code (forecasts.js au 1849e8a), corrigé au 1889c9f ; preuve : recette
    # navigateur L10 (espace synthétique à unités kg et pièce, totaux séparés, « jamais additionnées »).
    KnownDefect("ML-41", "P2", "Synthèse de la page Prévisions : unités et devises additionnées (reste de ML-32)",
                "forecasts.js l. 115-120 : somme de r.forecast et de r.revenue sur toutes les lignes filtrées, sans "
                "tenir compte de r.unit ni de la devise", "code",
                "synthèse par unité et par devise, jamais additionnées ; vérifié en recette navigateur", "L10"),
    # M04-L10 : ML-42 et ML-43 constatés en recette (HTTP et navigateur) ; xfail stricts au b81eebc, réussis ensuite.
    KnownDefect("ML-42", "P3", "Sentinelle « inconnue » publiée comme code de devise",
                "units.UNKNOWN (« inconnue ») remplace une devise inconnue ou mêlée dans l'historique ; service la "
                "recopie dans revenue_currency, currency des lignes et du détail de série, au lieu de null + motif",
                "test", "devise null + motif dès qu'elle n'est pas un code connu et unique", "L10"),
    KnownDefect("ML-43", "P1", "Tableau de bord inutilisable quand les produits ont plusieurs unités",
                "le serveur publie une série totale vide (units_mixed, aucun total commun, 8b1cda5) ; "
                "charts.forecastChart calcule Array(nH - 1) avec nH = 0 : RangeError, « Impossible d'afficher "
                "cette vue »", "test",
                "aucun graphique total tracé sans historique ; tableau de bord affiché avec les totaux par unité",
                "L10"),
    # M04-L10 : constatés pendant l'intégration (code de 1849e8a) ; preuves : tests/module04/test_m04_l10_defects.py
    # (xfail stricts aux fe6bf18 / 020058b, vérifiés en XFAIL sur le code de base, réussis ensuite).
    KnownDefect("ML-38", "P2", "Devise inconnue ou non euro affichée en euros",
                "service._revenue_kpi ne publie pas la devise d'un chiffre d'affaires mono-devise ; ui.money impose "
                "currency: \"EUR\" à tout montant", "test",
                "devise publiée avec le chiffre d'affaires ; devise inconnue déclarée et affichée sans symbole", "L10"),
    KnownDefect("ML-39", "P3", "Méthode non déclarée annoncée comme un repli",
                "predict.fallback_report et selection.coverage comptent fallback_method = non_declare (modèle sans "
                "trace, ex. XGBoost) parmi les replis ; l'avertissement de production l'annonce à l'utilisateur",
                "test", "non déclaré publié à part, jamais présenté comme un repli constaté", "L10"),
    KnownDefect("ML-40", "P2", "Changement de version des données à date égale non signalé",
                "service.alerts ne compare que la date des dernières ventes à production_trained_through ; une "
                "correction ou un retour arrière publiés sans nouvelle date laissent croire le modèle à jour",
                "test", "alerte de désalignement quand la version publiée diffère de celle du modèle", "L10"),
    # M04-L09 : ML-06 résolu (bloc d'étalonnage distinct depuis L02, couverture mesurée au test-dev du banc L09
    # et publiée au test de chaque run ; ancien run sans bloc distinct → abstention, jamais la sélection).
    KnownDefect("ML-06", "P2", "Quantiles calibrés sur les prévisions qui ont servi à sélectionner",
                "train.py l. 183 : uncertainty.fit_tables sur la validation du modèle retenu, puis appliqués au "
                "modèle de production réentraîné", "code",
                "calibration sur un bloc distinct de la sélection, couverture mesurée sur le test", "L09"),
    # M04-L09 : audit ciblé de src/models/uncertainty.py et de son branchement (protocole PROTOCOLE_L09.md) ;
    # preuves : tests/module04/test_m04_l09_uncertainty.py (xfail stricts au 1f2d8de, réussis ensuite).
    KnownDefect("ML-32", "P1", "Unités et devises perdues entre l'import et la prévision (réserve L08)",
                "ingest.normalize détecte la colonne d'unité / de devise puis ne la publie pas ; les totaux de "
                "predict.forecast et du service additionnent toutes les séries", "test",
                "unité et devise de chaque série tracées jusqu'aux prévisions ; totaux par unité ; « unité "
                "inconnue » déclarée sinon", "L09"),
    KnownDefect("ML-33", "P1", "Prévision manquante traitée comme une prévision nulle",
                "uncertainty.quantile : np.where(p > 0, …, zero) envoie NaN vers le quantile des zéros ; "
                "coverage compte ces lignes", "test",
                "aucun quantile pour une abstention ; abstentions comptées à part", "L09"),
    KnownDefect("ML-34", "P2", "Quantiles publiés sur des effectifs insuffisants",
                "uncertainty._fit : quantile des zéros sans effectif minimal ; quantiles de queue sur 20 lignes "
                "par tranche", "test", "effectif minimal par niveau, null + motif sinon", "L09"),
    KnownDefect("ML-35", "P2", "Rapports multiplicatifs instables près de zéro",
                "uncertainty.quantile : q = p × rapport pour p > 0, quantile des zéros pour p = 0 (discontinu)",
                "test", "quantile continu au voisinage de zéro", "L09"),
    KnownDefect("ML-36", "P2", "P95 unilatéral confondu avec un intervalle central à 95 %",
                "LEVELS = (0,1 ; 0,5 ; 0,9 ; 0,95) ; coverage publie la part y ≤ q", "test",
                "niveaux 2,5 % et 97,5 % étalonnés ; couverture des intervalles centraux publiée", "L09"),
    KnownDefect("ML-37", "P1", "Fourchette tirée des erreurs du test quand l'étalonnage s'abstient",
                "service.day_band retombe sur service.bands (quantiles des résidus de test_predictions.csv) ; "
                "la fourchette du total du tableau de bord aussi", "test",
                "null + motif quand l'étalonnage est insuffisant ; le test ne sert jamais à étalonner", "L09"),
    # M04-L08 : ML-04 résolu par la mesure (banc experiment_m04_l08.py, protocole PROTOCOLE_L08.md) et par la
    # qualification mesurée publiée par chaque run (horizons.qualify) ; ML-09 par la hiérarchie bottom-up
    # (src/forecasting/hierarchy.py) et ses contrôles, mesurés au banc et testés (test_m04_l08_horizons.py).
    KnownDefect("ML-04", "P1", "Horizons > 7 : précision non mesurée",
                "global_gbm entraînable aux horizons 14, 28, 90 depuis L04, mais aucune précision mesurée au-delà de "
                "7 jours ; inference.predict récursif jusqu'à 90 j", "banc",
                "horizon h entraîné ou refusé explicitement, et chaque horizon publié mesuré", "L08"),
    KnownDefect("ML-09", "P3", "Aucune cohérence hiérarchique", "prévisions série par série, sommes non "
                "réconciliées magasin / produit / total", "code", "niveaux agrégés mesurés et cohérents", "L08"),
    # M04-L08 : défauts reproduits par l'audit de src/inference/predict.py et des métriques (774abf2), xfail stricts
    # au commit 31aee5e (protocole L08), corrigés ensuite (tests/module04/test_m04_l08_horizons.py).
    KnownDefect("ML-28", "P1", "Prévisions réinjectées lues comme des ventes observées",
                "predict.forecast l. 197-200 : chaque bloc de H jours est réinjecté comme cible ; ETS, les replis "
                "(recent_levels) et la détection des séries sans historique les comptent comme jours observés",
                "test", "aucun modèle ni repli ne compte une prévision comme une vente observée", "L08"),
    KnownDefect("ML-29", "P1", "Séries dont le dernier jour diffère : horizons et blocs désalignés",
                "predict._future_frame part du dernier jour de chaque série, les blocs du premier jour futur global "
                "et h du dernier jour global : h <= 0 et jours finaux jamais prévus", "test",
                "origine commune, h de 1 à l'horizon pour chaque série, aucun jour omis", "L08"),
    KnownDefect("ML-30", "P2", "Prix inconnu compté comme un chiffre d'affaires nul dans les totaux",
                "predict.forecast l. 215-218 et service.dashboard : somme pandas qui ignore les NaN", "test",
                "total de chiffre d'affaires inconnu ou déclaré partiel dès qu'un prix manque", "L08"),
    KnownDefect("ML-31", "P2", "« weekly_WAPE » calculé sur tout l'horizon au-delà de 7 jours",
                "selection._weekly_wape et metrics.summarize : somme par série × origine, sans découpage en "
                "semaines (un bloc de 28 jours est appelé semaine)", "test",
                "erreur hebdomadaire calculée sur des semaines de 7 jours complètes", "L08"),
    # M04-L07 : règle de sélection re-décidée par simulation imbriquée sur la validation de DÉVELOPPEMENT
    # (tests/performance/experiment_m04_l07.py, PROTOCOLE_L07.md) ; ML-01 : xfail strict
    # test_no_inherited_setting_decided_on_test jusqu'au 19428a0, réussi ensuite.
    KnownDefect("ML-01", "P1", "Règle de sélection et choix de conception réglés sur le test",
                "configs/pipeline.yaml : reference_margin 0.25 « mesuré … test », calendar_events ajouté après "
                "consommation du test ; global_gbm.SCALING choisi sur « validation ET test »", "test",
                "toute règle et tout hyperparamètre fixés sur le seul jeu de développement ; jeu final scellé",
                "L02 (protocole), L06 (SCALING, calendrier, paramètres), L07 (marge supprimée)"),
    KnownDefect("ML-12", "P2", "Marge de référence qui garde LightGBM contre un meilleur candidat",
                "banc L00, entreprise courte : ETS 22 % meilleur en validation, sous la marge de 25 % → "
                "lightgbm retenu, pire modèle non naïf sur test-dev", "banc",
                "sélection évaluée par simulation de la décision sur plusieurs origines : marges 5, 10, 25 % sans "
                "gain (long, large), 25 % garde LightGBM à +48 % d'erreur (court) → référence supprimée", "L07"),
    # M04-L07 : moteur de sélection (src/forecasting/selection.py) ; preuve : xfail strict de
    # test_m04_l00_defects.py au 31e1631, réussi ensuite ; tests test_m04_l07_selection.py.
    KnownDefect("ML-03", "P2", "Sélection sur métrique indéfinie (NaN) arbitraire",
                "train.select_model : min() sur des scores NaN ; raison « la plus faible : naive (nan) »", "test",
                "un NaN n'est jamais classé ; aucun score défini → refus explicite", "L07"),
    # M04-L06 : stabilité selon la graine, mesurée sur la validation de DÉVELOPPEMENT (banc
    # tests/performance/experiment_m04_l06.py ; critère gelé de 5 % appliqué en développement seulement).
    KnownDefect("ML-11", "P2", "Instabilité de LightGBM selon la graine sur historique court",
                "banc L00 : weekly_WAPE test-dev de l'entreprise courte 0,117 / 0,106 selon la graine (9 %) ; "
                "L06, paramètres hérités, bloc de sélection : entreprise longue 0,1035 / 0,1088 (5,1 %)", "banc",
                "écart entre graines borné et publié : min_child_samples 300 → 0,2 % (longue) et 3,4 % (courte) "
                "en développement ; graine publiée dans describe()['training']", "L06"),
    # M04-L05 : baselines, replis, ETS, LightGBM (preuves : test_m04_l05_baselines.py et test_m04_l00_defects.py,
    # xfail strict au 83e6e7a ; ML-27 : lecture du code et test de la borne).
    KnownDefect("ML-05", "P2", "Prévision nulle silencieuse pour une série inconnue",
                "baselines : .fillna(0.0) (baselines.py l. 46, 54, 64) ; global_gbm.predict .fillna(0.0) "
                "(l. 460) masque une prévision manquante", "test",
                "série inconnue → repli déclaré (profil nouveau produit) ou absence explicite", "L05"),
    KnownDefect("ML-07", "P2", "Paramètre LightGBM eval_set déprécié",
                "global_gbm.py l. 363 : est.fit(..., eval_set=...) → LGBMDeprecationWarning", "test",
                "aucun avertissement de dépréciation, même arrêt anticipé (vérifié par différentiel)", "L05"),
    KnownDefect("ML-25", "P2", "Baselines saisonnières dégradées en silence aux horizons > 7",
                "baselines._lookup(t − 7k) avec k ≥ 1 : pour h > 7 le jour est après l'origine, absent de "
                "l'historique → repli silencieux sur la dernière vente ; même jour de semaine inconnu → idem", "test",
                "semaines observables k ≥ ⌈h/7⌉ ; jour inconnu → semaine observée précédente ; repli tracé", "L05"),
    KnownDefect("ML-26", "P2", "ETS ajusté sur des valeurs surtout interpolées ; échecs remplacés en silence",
                "baselines._ets_forecast : len(y) < 28 compte les jours calendaires (inconnus compris) puis "
                "interpolate() ; toute exception → None → seasonal_naive sans trace", "test",
                "nombre minimal de jours OBSERVÉS ; échec, non-convergence et repli comptés et tracés", "L05"),
    KnownDefect("ML-27", "P3", "Processus ETS parallèles non bornés par la mémoire",
                "baselines._pool : max_workers = os.cpu_count() quel que soit la RAM libre (machine de 16 Go, "
                "souvent < 2 Go libres)", "code",
                "nombre de processus borné par la mémoire libre mesurée et publié", "L05"),
    # M04-L04 : caractéristiques du modèle global (preuves : test_m04_l04_features.py, xfail au 4904fe9).
    KnownDefect("ML-20", "P1", "Lags « même jour de semaine » lus après l'origine quand h > 7",
                "global_gbm._features : wd_k = Y[:, t - 7k] avec k ≥ 1 ; pour h > 7, t - 7 > o (vente future à "
                "l'apprentissage, NaN en prévision) ; idem store_dow / tot_dow s'ils étaient étendus", "test",
                "toute caractéristique d'une origine o ne lit que des jours ≤ o, pour h = 1 … 90", "L04"),
    KnownDefect("ML-21", "P2", "Jour inconnu compté comme vente nulle dans les agrégats",
                "global_gbm._Panel : np.nan_to_num(Y) puis sommes divisées par 28 jours calendaires (prod_m28, "
                "store_m28, store_dow, tot_dow, an dernier)", "test",
                "agrégats rapportés aux seuls jours observés ; aucun jour observé → indéfini (NaN)", "L04"),
    KnownDefect("ML-22", "P2", "Divisions par epsilon dans les caractéristiques",
                "global_gbm : max(sm28, 1e-6), max(tot56, 1e-6), max(nz, 1e-3) → ratios arbitraires (10^6)", "test",
                "dénominateur nul → valeur indéfinie (NaN), jamais un epsilon ni un infini", "L04"),
    KnownDefect("ML-23", "P2", "Identifiants composites ambigus ou découpés sur le séparateur",
                "global_gbm : magasin retrouvé par k.split(' / ') ; join_key confond (« A / B », « C ») et "
                "(« A », « B / C ») : deux séries fusionnées en silence", "test",
                "identifiants pris dans les colonnes ; clé ambiguë refusée explicitement", "L04"),
    KnownDefect("ML-24", "P3", "Arrêt anticipé mesuré avec les promotions réelles futures",
                "global_gbm.fit : la réserve interne lit on_promo réel des jours prévus (oracle) alors que la "
                "sélection et la production sont « sans plan »", "test",
                "réserve interne dans le scénario de sélection (sans plan)", "L04"),
    KnownDefect("ML-08", "P2", "Cible et statuts de jour non exploités",
                "cible = quantité brute ; retours ignorés ; jours « imputed » traités comme observés ; ruptures "
                "seulement censurées ; day_status et price_source non lus par l'entraînement", "test",
                "cible et statuts documentés, utilisés et testés", "L01"),
    KnownDefect("ML-10", "P3", "MASE ignore en silence les séries d'échelle nulle",
                "metrics.mase_scales : séries dont l'échelle naïve est 0 exclues sans compte publié", "test",
                "nombre de séries exclues publié avec la MASE", "L01"),
    # M04-L02 : preuves dans tests/module04/test_m04_l02_protocol.py (et _consolidation.py pour ML-15).
    # M04-L03 : vérifications ciblées du protocole L02 (preuves : test_m04_l03_checks.py).
    KnownDefect("ML-16", "P2", "Jours cibles communs aux blocs de sélection et d'étalonnage",
                "protocol.split_origins coupe les origines sans tenir compte de l'horizon : horizon 14, pas 7 → "
                "fenêtres de la fin de sélection et du début d'étalonnage chevauchantes", "test",
                "purge : aucune date cible commune aux deux blocs, quel que soit l'horizon", "L03"),
    KnownDefect("ML-17", "P2", "Série inconnue à l'origine prévue par le backtest",
                "backtest prévoit toute série présente dans la fenêtre, y compris un produit ou magasin apparu après "
                "l'origine (connaissance anticipée de son existence)", "test",
                "seules les séries observées au plus tard à l'origine sont prévues ; exclusions comptées", "L03"),
    KnownDefect("ML-18", "P3", "Versions de plan dépendantes de l'ordre des lignes",
                "availability._merge_plan : drop_duplicates(keep='last') après filtrage par known_since ; versions "
                "contradictoires de même date acceptées", "test",
                "dernière version disponible à l'origine retenue ; contradiction refusée", "L03"),
    KnownDefect("ML-19", "P2", "Colonnes observées acceptées comme connues d'avance",
                "config : known_future non contrôlé (stock, cible, retours, statut) ; le scénario oracle transmet "
                "alors leurs valeurs futures réelles", "test",
                "configuration refusée ; colonnes observées jamais transmises comme futur", "L03"),
    KnownDefect("ML-02", "P1", "Validation et sélection avec les promotions futures réelles",
                "on_promo est known_future (non reporté) : le backtest lit la promotion réelle, la production "
                "suppose 0 sans plan (backtest.ProductionDefaults n'est pas utilisé pour sélectionner)", "test",
                "sélection et métriques publiées dans le scénario d'information réellement disponible", "L02"),
    KnownDefect("ML-13", "P2", "Retours inconnus ou invalides comptés comme zéro en cible nette",
                "target.prepare : quantity_returned.fillna(0.0) ; un retour négatif n'est pas refusé", "test",
                "retour inconnu ou invalide → jour non admissible (motif publié) en cible nette", "L02"),
    KnownDefect("ML-14", "P3", "Politique de cible relue sans contrôle d'intégrité",
                "target.policy_of_run reconstruit la politique sans recalculer l'empreinte ni vérifier la version",
                "test", "empreinte recalculée et version connue, sinon refus explicite", "L02"),
    KnownDefect("ML-15", "P3", "Provenance de prix reportée comptée comme inconnue",
                "target.prepare compare price_source à « carried » ; M03 publie « carried_forward » → rapport "
                "L01 : 490 jours « sans prix connu » au lieu de 4 (comptage seul, entrées du modèle inchangées)",
                "test", "valeurs du contrat M03 reconnues, comptage exact", "L02"),
)}


def known_defect(ident: str, detail: str):
    if ident not in KNOWN_DEFECTS:
        raise KeyError(f"défaut ML inconnu : {ident}")
    d = KNOWN_DEFECTS[ident]
    return pytest.mark.xfail(strict=True, raises=AssertionError,
                             reason=f"{ident} [{d.severity}] {d.title} — {detail} (lot {d.lot})")
