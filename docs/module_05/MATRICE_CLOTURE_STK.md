# M05 — Matrice de clôture des défauts STK (28/12/2026)

État de clôture de STK-01 à STK-26. Source de vérité historique : `REGISTRE_DEFAUTS_STOCK.md` (conservé, non
réécrit) ; cette matrice en donne l'**état final** avec une règle stricte : un défaut n'est « résolu » que si le
comportement fautif a disparu du code et qu'un test le prouve. Un avertissement, un libellé ou la seule présence
d'un test ne suffit jamais : le défaut est alors « confiné ».

Statuts : **résolu** · **partiellement résolu** · **confiné** (le défaut existe, ses effets sont bornés et
signalés) · **ouvert** · **limitation scientifique** (pas un défaut d'implémentation ; une méthode reste à établir)
· **optimisation reportée**. Priorité = priorité de suite (haute, moyenne, basse, aucune). Les réserves M04
(ML-45, ML-46, REEL-BIAIS, REEL-Z1) sont **inchangées** et hors de cette matrice.

| ID | Grav. | Défaut (court) | État final | Preuve / test | Correction | Limite restante | Conséquence utilisateur | Prio. |
|---|---|---|---|---|---|---|---|---|
| STK-01 | P1 | Aucune donnée opérationnelle (stock daté, commandes, délais, contraintes, coûts) | partiellement résolu | `test_m05_l01_contract.py`, `test_m05_l09_api.py`, `test_m05_l10_promotions.py` ; recettes HTTP L09/L10 | contrat `horizon.inventory` (8 tables), import guidé, saisie tracée, promotions annoncées | validation finale non concluante (L11), transfert non démontré (L11-TRANSFERT) ; aucune donnée réelle | les données sont acceptées et lues ; les propositions restent expérimentales | moyenne |
| STK-02 | P1 | `stock_90` tiré d'une table commune ; « 9 sur 10 » faux par produit | confiné | `test_m05_l10_stock90.py` | nouveau moteur étalonné par série / profil homogène ; `stock_90` retiré du mode simple | ancien calcul conservé en mode expert sous « quantile 90 % des ventes sur 7 jours, commun » | aucune promesse par produit ; l'expert voit un ancien indicateur nommé comme tel | basse |
| STK-03 | P1 | Prévision nulle (Z1) → petit stock commun qui ne couvre pas une reprise | confiné | `test_m05_l07_decisions.py`, `test_m05_l10_stock90.py` | nouveau moteur : Z1, reprise, prévision nulle = C (revue humaine) | ancien `stock_90` expert inchangé ; Z1 M04 conservée (D-M04-105) | décision humaine demandée, jamais de quantité | basse |
| STK-04 | P2 | Couverture publiée hors semaines censurées ; juge les ventes, pas la demande | partiellement résolu | `test_m05_l03_protection.py` | nouveau moteur : fenêtres censurées exclues et comptées, B / C selon la part de rupture | couverture de suivi hebdomadaire M04 (`tracking.py`) inchangée | la couverture affichée cite sa population et ses exclusions | moyenne |
| STK-05 | P1 | « 9 fois sur 10 (mesuré) » par produit | résolu | `test_m05_l10_stock90.py`, recette navigateur L09/L10 (aucune promesse) | textes retirés et remplacés | — | aucune promesse par produit | aucune |
| STK-06 | P1 | « Commandez le stock conseillé » | résolu | `test_m05_l10_stock90.py`, `test_m05_l10_ux.py`, `test_m04_l13_monitoring.py` | aucune consigne ; quantité seulement en A, B conditionnelle, C sans quantité | — | aucune consigne d'achat ; aucune commande passée | aucune |
| STK-07 | P2 | Rupture lue sur le stock de fin de journée ; stocks confondus | ouvert | `test_m05_l01_contract.py` (mesures distinctes) | mesures distinctes dans le contrat ; ancienne colonne non réinterprétée | statut de jour ancien (M03/M04) inchangé | une rupture intrajournalière peut être mal datée dans l'historique | moyenne |
| STK-08 | P2 | Stock conseillé toujours sur 7 jours | confiné | `test_m05_l03_protection.py`, `test_m05_l10_stock90.py` | nouveau moteur : durée L ou R + L déclarée ; horizon non évalué = B | ancien `stock_90` expert reste sur 7 jours, libellé | aucun effet en mode simple | basse |
| STK-09 | P2 | « Compléter votre fichier » écrit des prévisions moyennes dans une colonne « Qté à commander » | confiné | `test_m05_l01_confinement.py`, recette HTTP L10-BIS | colonne de commande jamais remplie ; export dédié « pas un bon de commande » | l'assistant écrit toujours une prévision de ventes (colonne distincte) | l'utilisateur reçoit une prévision, jamais une quantité de commande | basse |
| STK-10 | P2 | Conseils globaux « commandez un peu moins » | résolu | recette navigateur, `test_m05_l10_ux.py` | conseils retirés ; motifs par série | — | aucun conseil global | aucune |
| STK-11 | P3 | Suivi global ; absence d'alerte ≠ stabilité | partiellement résolu | `test_m05_l10_journal.py` | journal, réponses, rapprochement, alertes par produit à règles versionnées, effectifs | dérive d'un profil minoritaire invisible tant que l'effectif est faible | « aucune alerte ne signifie pas une bonne performance » affiché | basse |
| STK-12 | P3 | Historique court : aucun quantile, donc aucune aide | limitation scientifique | `test_m05_l06_methods.py` (L06-D mesuré) | simulation conditionnelle seulement | aucune table propre sous un an d'historique (ML-45) | décision humaine, avec simulation sous hypothèses | moyenne |
| STK-13 | P2 | Capacité vérifiée le seul jour d'arrivée | résolu | `test_m05_l06_feasibility.py` | borne sur chaque jour projeté ; C `capacite_stockage_depassee` (D-M05-48) | — | aucune A qui dépasse la capacité déclarée | aucune |
| STK-14 | P1 | Biais de sélection de l'exécution en boucle fermée | ouvert | `RAPPORT_L08_A.md`, `RAPPORT_L08_B.md` | partiel (mesure `attente_clients`, F1 rejeté) | réseau, fournisseur variable, pièces sans A positive ; non jugé par L11 | aucune politique recommandable pour ces profils | haute |
| STK-15 | P2 | Auto-dégradation par la censure | ouvert | `RAPPORT_L08_B.md` (R15 rejetée) | aucune (référence conservée) | une rupture d'une politique dégrade ses propres A | davantage de B que nécessaire après une rupture | haute |
| STK-16 | P2 | Reprise masquée par un jour censuré | résolu | `test_m05_l08a_reproduction.py` (STK-16) | reprise sur jours non fermés ; C `inactivite_indeterminee` | Z1 inchangée | revue humaine en cas de doute | aucune |
| STK-17 | P3 | G1 jamais qualifié en révision périodique | résolu | benchmark L08-A (mélange 88 → 0, 57 → 0) | reports de fermetures connues non comptés comme délais | — | — | aucune |
| STK-18 | P3 | Péremption non traitée par les politiques | ouvert | `RAPPORT_L08_A.md` (P1 rejetée) | outil de mesure livré ; aucune politique adoptée | coûts de péremption absents des coûts comparables | aucune promesse sur les pertes ; « périssables » sans politique recommandable | moyenne |
| STK-19 | P1 | Étalonnage M05 impossible sur les artefacts d'un run M04 | partiellement résolu | `test_m05_l08a_bis_backcast.py`, recette 50592 | procédure glissante `backcast` v2 pour les modèles sans état | modèles à état → C `etalonnage_historique_indisponible` | pas de A pour un modèle M04 à état | moyenne |
| STK-20 | P2 | M05 ignorait qualification d'horizon, unités, intervalles M04 | résolu | `test_m05_l08a_bis_contract.py` (19 tests), recette 50592 | contrat versionné `forecast_contract` v1 (`CONTRAT_M04_M05.md`) | — | unité inconnue ou horizon non qualifié signalés | aucune |
| STK-21 | P2 | Fournisseur variable : 100 % C `etalonnage_heterogene` | ouvert | 50583, 50585, L08-B (0 A sur 52001-52020) | aucune (protection conservée) | aucune décision Horizon à délais variables | décision humaine | haute |
| STK-22 | P2 | 900 C sur 1 000 réf. au banc L10 (volumes hétérogènes dans un profil) | limitation scientifique | `DIAGNOSTIC_STK22.md` | aucune (aucun seuil abaissé) | ajouter des références peut déclasser des références stables | beaucoup de C sur un grand espace hétérogène, motif affiché | haute |
| STK-23 | P2 | Performance à 1 000 réf. | optimisation reportée | `RAPPORT_PERFORMANCE_STK23.md`, `test_m05_l10bis_perf.py` | 91,5 s / 1 873 Mio → **58,8 s / 1 101 Mio** (premier calcul), **39,6 s / 852 Mio** (cache) | mesuré sur le banc et cette machine seulement ; 2 500 et 10 000 réf. **non mesurés, aucune revendication** | calcul en tâche de fond, annulable, jeu précédent consultable | moyenne |
| STK-24 | P2 | Annulation d'un calcul relu du cache → « erreur interne » (Windows) | résolu | `test_m05_l10bis_perf.py` | écriture d'état tolérante à la lecture concurrente | — | annulation fiable | aucune |
| STK-25 | P1 | Runner L11 inexécutable sous Windows avec un venv (`os.getppid()`) | résolu (runner successeur) | `test_m05_l11_bis_runner.py` | jeton aléatoire du contrôleur (runner L11-BIS) | runner L11 gelé conservé tel quel ; **conséquence : L11 non concluante, 95001-95010 consommées** | aucune (outil de validation) | aucune |
| STK-26 | P1 | Surveillance du runner L11-BIS bloquée sur stdin hérité (Windows) | résolu (runner successeur) | `test_m05_l11_transfert_runner.py` (21 tests) ; **observé** : L11-TRANSFERT 10/10 unités sous Windows sans blocage | canal de contrôle dédié, stdin `DEVNULL`, descendance confinée (D-M05-113) | runner L11-BIS conservé ; **conséquence : P-RÉEL L11-BIS interrompue, 96001-96010 consommées** | aucune (outil de validation) | aucune |

Défaut mineur d'interface encore ouvert : **L10-10** (à 320 px, un bouton dépasse légèrement de sa carte, aucun
débordement de page). Défauts L09-1 à L09-5 et L10-1 à L10-9, L10-11 : résolus (registre).

## Synthèse

| État | Défauts |
|---|---|
| résolu | STK-05, 06, 10, 13, 16, 17, 20, 24, 25, 26 |
| partiellement résolu | STK-01, 04, 11, 19 |
| confiné | STK-02, 03, 08, 09 |
| ouvert | STK-07, 14, 15, 18, 21 |
| limitation scientifique | STK-12, 22 |
| optimisation reportée | STK-23 |

Aucun défaut P1 ouvert n'est non confiné dans le parcours utilisateur : STK-14 et STK-21 donnent des B/C (jamais
une A trompeuse) et l'interface dit que, hors profil de type supermarché, aucune politique n'est qualifiée (le
profil n'est jamais déduit) ; STK-01 et STK-19 sont
partiels mais bornés par l'abstention (C) et la qualification expérimentale affichée.
