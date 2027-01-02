# Registre transversal des risques

Date : 02/01/2027, `main` `fc2ec51`. Registre unique pour la priorisation. Les registres de module restent la source
détaillée de leurs défauts.

- **Gravité** : P1 à traiter avant l'étape indiquée ; P2 importante ; P3 mineure. Aucun P0 trouvé.
- **Probabilité** : donnée seulement si elle est estimable. « ? » = inconnue.
- **Difficulté** : S (un petit changement), M (un lot), L (plusieurs lots).
- **Échéance** : A avant M07 · B pendant M07 · C avant un pilote · D avant une exposition publique.
- **Bloquant** : pour l'étape de la colonne « Échéance ».

## Suivi du lot C00 (02/01/2027)

| Id | État | Ce qui reste |
|---|---|---|
| TRV-01 | corrigé sur la branche C00, non fusionné | jeux antérieurs annoncés périmés : un recalcul est nécessaire |
| TRV-02 | corrigé sur la branche C00, non fusionné | pas de pointeur ni de retour arrière de modèle (TRV-08) |
| TRV-03 | corrigé sur la branche C00, non fusionné | orphelins anciens signalés, à traiter par le propriétaire |
| TRV-04 | corrigé sur la branche C00, non fusionné | sauvegarde toujours manuelle et sur la même machine (TRV-09) |

Détail : [RAPPORT_C00.md](../consolidation_c00/RAPPORT_C00.md). Le tableau ci-dessous décrit l'état avant C00.

## Défauts et risques

| Id | Module | Risque | Preuve | Impact utilisateur | Grav. | Prob. | Diff. | Dépend de | Recommandation | Éch. | Bloquant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TRV-01 | 04-05 | Recommandations « actuelles » après un changement de calendrier ; le recalcul resert l'ancien jeu | observé ; `recommend.py` `staleness`, `set_id` | décision sur des chiffres dépassés | P1 | certaine dès qu'on modifie le calendrier après un calcul | S | — | inclure l'empreinte de `settings.yaml` dans la fraîcheur et l'identifiant | A | oui |
| TRV-02 | 01-04-05 | Les stocks peuvent utiliser un run non publié | observé, cas fabriqué ; `recommend._active_run` | prévisions et stocks fondés sur deux modèles | P1 | ? | S | — | une seule fonction de choix, puis un pointeur en M07 | A | oui |
| TRV-03 | 02 | Rattachement conservé après suppression d'un espace | observé ; `store.delete_workspace`, `workspace_bindings` | nom refusé ; nom saisi visible par une autre organisation | P1 si plusieurs organisations, P2 en local | certaine si un nom est réutilisé | S | — | retirer le rattachement, nettoyer en cas d'échec, tester entre organisations | A | oui pour C |
| TRV-04 | 03-06 | Sauvegarde en ligne sans les vues enregistrées | observé ; `workspace/backup.py` | vues perdues à la restauration | P2 | faible : outil sans commande | S | — | les ajouter, ou retirer l'outil au profit de la sauvegarde à froid | A | non |
| TRV-05 | tous | `main` sans protection active, alertes GitHub désactivées | réglages lus le 02/01/2027 | erreur de manipulation ou secret publié | P1 | faible | S | propriétaire | appliquer la politique de [PREPARATION_MODULE_07.md](PREPARATION_MODULE_07.md) §6 | A | oui |
| TRV-06 | 02 | SEC-06 : charge réelle et flux de bout en bout non mesurés | `RAPPORT_CONSOLIDATION_MODULES_01_02_03.md` | indisponibilité | P1 | ? | M | préproduction | mesurer en préproduction | D | oui |
| TRV-07 | 02 | SEC-07 : HTTPS, domaine et proxy absents ; limite par adresse à adapter | même source ; `src/security` | comptes exposés ou blocage collectif | P1 | certaine si exposé en l'état | M | hébergement | proxy de confiance explicite, HTTPS, recette | D | oui |
| TRV-08 | 04-07 | Aucun pointeur, statut, empreinte ni retour arrière de modèle ; SHA du code absent du run | `models/registry.py`, `models/train.py` | mauvais modèle impossible à retirer proprement | P1 | ? | M | TRV-02 | M07-L01 | B | oui pour C |
| TRV-09 | 02-03-07 | Sauvegarde manuelle, même machine, non chiffrée ; restauration jamais essayée ailleurs | `cold_backup.py` ; session du 02/01 | perte totale si le disque casse | P1 | faible, effet maximal | M | choix du support | M07-L02 | B | oui pour C |
| TRV-10 | 04 | Qualité non démontrée sur données réelles ; forts biais en développement | [BILAN_SCIENTIFIQUE.md](BILAN_SCIENTIFIQUE.md) §2 | prévisions trop basses sans le savoir | P1 | élevée hors du profil « régulier » | L | données, accord daté | L15 sous protocole existant | C | oui pour une promesse chiffrée |
| TRV-11 | 05 | Aucune politique de stock validée ; le secours porte ≈ 64 % des unités | `docs/module_05/SYNTHESE_VALIDATION.md` §3 | gain attribué à tort à Horizon | P1 | élevée | L | TRV-10 | garder l'aide conditionnelle ; nouvelle campagne dédiée | C | oui pour une commande automatique |
| TRV-12 | 06 | Aucun utilisateur réel | `PROTOCOLE_TEST_UTILISATEURS.md` non exécuté | mauvaise compréhension des niveaux A/B/C | P1 | ? | M | participants | 5 séances avant le pilote | C | oui |
| TRV-13 | 07 | Aucune surveillance ni alerte technique | seules routes de santé | panne découverte par l'utilisateur | P2 | moyenne | M | TRV-08 | M07-L03 | B | oui pour C |
| TRV-14 | tous | Chaîne de dépendances : pas d'audit, verrou sans empreintes, actions et image non figées | `.github/workflows/`, `requirements.lock`, `Dockerfile` | faille connue non signalée | P2 | ? | S | — | M07-L05 ; alertes GitHub dès A | B | oui pour D |
| TRV-15 | 01-05 | Versions, runs, journaux, audit et sessions sans purge | `versions.retention_report` (simulation) | disque plein | P2 | croissante ; voir [BILAN_PERFORMANCES.md](BILAN_PERFORMANCES.md) §3 | M | TRV-09 | purge décidée, après sauvegarde vérifiée | B | non |
| TRV-16 | 05 | Calcul des recommandations long et gourmand | `RAPPORT_PERFORMANCE_STK23.md` | 59 s et 1,1 Gio à 1 000 références | P2 | certaine à ce volume | L | équivalence exacte | attendre un besoin réel | C | non sous 1 000 références |
| TRV-17 | 05 | Délais variables et promotions mal couverts | STK-21, STK-14, `MATRICE_CLOTURE_STK.md` | rupture ou surstock | P2 | moyenne | L | données de livraison | avertir, mesurer au pilote | C | non |
| TRV-18 | 04 | Historique court : intervalles absents, peu d'horizons | L11, critère C5 | incertitude non chiffrée | P2 | certaine sous ≈ 6 mois | M | données | critère d'entrée du pilote | C | non |
| TRV-19 | 03 | Mémoire d'import et d'entraînement sur gros jeux | ING-16 ; rapports K5 | refus ou lenteur | P2 | élevée sur 16 Go | M | matériel | machine adaptée avant d'optimiser | C | non |
| TRV-20 | 02 | Réinitialisation du mot de passe en console seulement | `NOTE_PASSWORD_RESET.md` | compte bloqué | P2 | moyenne | M | courriel | acceptable en pilote accompagné | D | oui |
| TRV-21 | 04-05 | Deux calendriers sans contrôle croisé ; jour de stock en UTC | `forecasting/calendar.py`, table `calendar` d'inventaire | résultats difficiles à expliquer | P2 | ? | M | TRV-01 | avertissement d'abord | B | non |
| TRV-22 | 02 | Journal d'audit sans rétention ; durées des données personnelles non définies | `src/security` | obligation légale non couverte | P2 | ? | M | décision du propriétaire | fixer les durées | C | oui pour C |
| TRV-23 | 03-06 | UX-59 : première ouverture lente des analyses | `ETUDE_UX59_L10_BIS.md` | 2 s à 5 000 références, une fois | P3 | certaine à grand volume | M | règle de sauvegarde | lot M03 séparé | C si plus de 5 000 références | non |
| TRV-24 | 06 | Mémoire du navigateur, un seul moteur, aucun lecteur d'écran | UX-101, UX-117, V-A11Y-02 | lenteur après un long usage ; accès non prouvé | P2 | ? | M | — | essais Firefox et NVDA | C | non |
| TRV-25 | tous | 12 cycles entre paquets, 21 fonctions de plus de 120 lignes | analyse du code | corrections plus lentes | P3 | — | L | — | pas de refonte ; découper au besoin | B | non |
| TRV-26 | 01-02 | Quota vérifié aux dépôts, pas aux entraînements ni aux journaux | `src/security`, `queue.py` | une organisation occupe la machine | P2 | faible en pilote unique | M | — | limite par organisation | D | oui |
| TRV-27 | 07 | API sans version ni documentation publiée | `src/serve` | intégration externe fragile | P3 | nulle sans client externe | M | un client réel | M07-L06 conditionnel | D | non |
| TRV-28 | 02 | Quatre incidents GitGuardian historiques non classés (GG-04) | `CLAUDE.md` | alerte réelle noyée | P3 | faible | S | propriétaire | classer les fausses alertes | A | non |
| TRV-29 | 05 | Sur grand catalogue, le banc ne produit plus aucune recommandation A | `RAPPORT_PERFORMANCE_STK23.md` §5 : 0 A, 69 B, 931 C à 1 000 références ; STK-22 | l'outil ne conclut presque jamais | P1 | élevée si le catalogue est hétérogène | L | TRV-10 | mesurer la part A/B/C sur les données du pilote avant toute promesse ; ne pas abaisser les seuils | C | oui pour promettre une aide à la commande |

## Par échéance

| Échéance | Identifiants |
|---|---|
| A — avant M07 | TRV-01, 02, 03, 04, 05, 28 |
| B — pendant M07 | TRV-08, 09, 13, 14, 15, 21, 25 |
| C — avant un pilote | TRV-10, 11, 12, 16, 17, 18, 19, 22, 23, 24, 29 ; plus 08, 09 et 13 terminés |
| D — avant une exposition publique | TRV-06, 07, 20, 26, 27 ; plus 14 terminé |
