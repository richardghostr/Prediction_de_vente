# M05 — Registre des risques (ouvert en L10, 28/12/2026)

Risques **ouverts** du module 05 après L10. Les défauts techniques sont dans `REGISTRE_DEFAUTS_STOCK.md` ; ce registre
dit ce qui peut tromper un utilisateur ou un décideur, et ce qui le contient.

| ID | Risque | Gravité | Contenu par | Suite proposée |
|---|---|---|---|---|
| R-L10-1 | **Aucune validation indépendante** : les A du supermarché reposent sur un transfert observé sur 3 graines de développement (L09-A) ; graines finales 95001-95010 fermées | élevée | qualification « expérimentale » affichée, avertissement dans chaque jeu, aucune adoption commerciale | L11 (`PROTOCOLE_L11.md`, proposé) |
| R-L10-2 | **Information du jour non lue** : une décision au jour `t` ne lit que ce qui était connu au début de `t` ; un relevé ou une promotion importés le matin ne sont lus que le lendemain | moyenne | lignes comptées et signalées dans le bandeau (`known_after_decision`), promotion du jour publiée (D-M05-97) | décision du propriétaire : garder la convention (cohérente avec la simulation) ou admettre une heure de décision déclarée par l'espace ; à pré-enregistrer avant toute mesure |
| R-L10-3 | **Promotions non intégrées à la prévision** : une A touchée devient B ; l'effet d'une promotion n'est jamais chiffré | moyenne | déclassement A → B, texte « non prise en compte », simulateur sous hypothèses | une comparaison avec plan M04 exigerait un protocole pré-enregistré et un étalonnage avec plan (hors L11) |
| R-L10-4 | **Hétérogénéité d'étalonnage à grande échelle** (STK-22) : 900 C sur 1 000 au banc L10 quand les volumes d'un même profil varient fortement | moyenne | C publié avec motif ; aucun seuil abaissé | profils de volume plus fins, à pré-enregistrer ; le banc L10 n'est pas représentatif d'un vrai magasin à 1 000 références |
| R-L10-5 | **Performance** (STK-23) : 86,8 s et 1 874 Mio à 1 000 références (objectif < 20 s, < 500 Mio) ; 10 000 non mesuré (RAM) | moyenne | calcul en tâche de fond, annulable, jeu précédent consultable ; garde-fou mémoire ; plafond `MAX_SERIES` | reconstitution M04 (43 s, code M04) et chaîne de décision (24 s) à optimiser ; mesure à 10 000 sur machine adaptée |
| R-L10-6 | **Mesures du suivi lues comme performance du moteur** | moyenne | texte « ces mesures décrivent vos décisions… elles ne mesurent pas la qualité du moteur » ; effectifs publiés ; « non évalué » avec motif | aucune |
| R-L10-7 | **Absence d'alerte lue comme bonne santé** ; dérive d'un profil minoritaire invisible tant que l'effectif est faible (STK-11) | faible à moyenne | « Aucune alerte ne signifie pas une bonne performance » ; règles et effectifs minimaux publiés | alerte par profil agrégé, à pré-enregistrer |
| R-L10-8 | **Volume du journal** : ≈ 112 Mo par an pour 100 références, ≈ 1,12 Go pour 1 000 (non compressé, 7 décisions par semaine) | faible | archivage mensuel vérifié (simulation par défaut) | confirmer la cadence réelle ; compression mesurée à l'usage |
| R-L10-9 | **Onglet Prévisions (M04)** : la règle Z1 reste visible dans l'onglet Prévisions, hors du périmètre M05 | faible | mode simple de Stocks sans code interne | revue de l'onglet Prévisions (M04) |
| R-L10-10 | STK-14, STK-15, STK-18, STK-21 (L08-B) : réseau, fournisseur variable, pièces sans A positive ; auto-dégradation par la censure ; péremption ; délais variables | élevée pour ces profils | « aucune politique recommandable » ; profil jamais déduit ; qualification limitée au supermarché | hors L10 ; décision du propriétaire |

## Actualisation L10-BIS (28/12/2026)

| ID | Risque | Gravité | Contenu par | Suite proposée |
|---|---|---|---|---|
| R-L10-2 | (actualisé) information du jour non lue | moyenne | bandeau par table : quoi, combien, connu quand (UTC) ; « une décision en cours de journée n'est pas encore proposée » | contrat intrajournalier spécifié (`CONTRAT_SUIVI_DECISIONS.md` §10), non implémenté |
| R-L10-4 | (actualisé) STK-22 : un espace de centaines de références de volumes variés n'a presque que des C | moyenne | diagnostic publié ; aucune A trompeuse | protocole distinct (classes de volume, variance ajustée, exclusion par série) |
| R-L10-5 | (actualisé) STK-23 : premier calcul 58,8 s / 1 101 Mio à 1 000 réf. ; 2 500 et 10 000 non mesurés | moyenne | tâche de fond, annulation, cache de reconstitution | optimiser la chaîne de décision avec preuve d'équivalence au dernier bit |
| R-L10-11 | **Début de journée = 00:00 UTC** : aucun fuseau déclaré par espace ; pour un magasin en UTC+1 ou UTC+2, une ligne connue entre minuit local et minuit UTC peut être lue la veille de ce que l'utilisateur pense | faible à moyenne | heure affichée explicitement « UTC » ; aucune heure fabriquée | fuseau déclaré par espace (contrat §10) |
| R-L10-12 | **Ajouter des références peut déclasser des références stables** (STK-22, scénarios E et F) | moyenne | motif `etalonnage_heterogene` par série, explication | idem R-L10-4 |
| R-L10-13 | **Cache de reconstitution relu à tort** si une dépendance échappait à la clé | faible | clé : organisation, espace, version des données, run, modèle, configuration, réglages, procédure, origine, code de tous les paquets de prévision, panneau lu ; contrôle SHA-256 ; tests par dépendance | toute nouvelle dépendance doit entrer dans `recon_cache.key` |
| R-L10-14 | **Verdicts L11 sur moteur simplifié lus comme validation du produit** | moyenne | protocole : P-SIMPLIFIÉ et P-RÉEL séparés, aucune recommandation globale si une entreprise échoue | rapport L11 explicite sur la portée |

## Actualisation de clôture (28/12/2026)

État final des risques après L11, L11-BIS et L11-TRANSFERT. Les lignes ci-dessus restent l'historique ; ce tableau
fait foi. Matrice des défauts : `MATRICE_CLOTURE_STK.md` ; synthèse scientifique : `SYNTHESE_VALIDATION.md`.

| ID | Risque | Gravité | Contenu par | État | Suite |
|---|---|---|---|---|---|
| R-L10-1 | **Aucune validation indépendante concluante** : L11 non concluante (STK-25), L11-BIS close à titre exceptionnel (analyse provisoire), L11-TRANSFERT « transfert non démontré » ; aucune donnée réelle | élevée | qualification « expérimentale », message produit actualisé (D-M05-116) : « la validation indépendante n'a pas démontré… » ; aucune recommandation globale | **ouvert** | protocole indépendant, nouvelles graines, données réelles autorisées |
| R-C-1 | **Gains lus comme ceux de M04** alors que la politique est hybride (≈ 64 % des unités T2 commandées par le secours) | moyenne | `SYNTHESE_VALIDATION.md` §3 ; aucune revendication de gain dans le produit | ouvert | mesurer le rôle du secours dans un protocole dédié |
| R-C-2 | **Généralisation à un autre modèle M04** : toutes les campagnes ont retenu `weekday_mean` | moyenne | synthèse §5 ; modèle actif affiché (mode expert) | ouvert | campagne où la sélection retient `global_gbm`, ETS ou un ensemble |
| R-C-3 | **Critère de durée moyenne fragile** (97004 : un épisode) | faible (méthode) | verdict appliqué tel quel ; aucun effectif ajouté après coup | ouvert | effectif minimal pré-enregistré dans le prochain protocole |
| R-L10-2 | information du jour non lue (début de journée UTC, R-L10-11) | moyenne | bandeau « connu après la décision » | ouvert | contrat intrajournalier et fuseau par espace |
| R-L10-3 | promotions non chiffrées | moyenne | A → B, simulateur sous hypothèses | ouvert | protocole promotions quantitatives |
| R-L10-4, R-L10-12 | STK-22 (hétérogénéité, déclassement collectif) | moyenne | C motivé, aucun seuil abaissé | limitation scientifique | protocole distinct |
| R-L10-5 | STK-23 performance (58,8 s / 1 101 Mio ; 39,6 s / 852 Mio en cache, 1 000 réf., banc et machine mesurés) | moyenne | tâche de fond annulable, cache | optimisation reportée | aucune revendication pour 2 500 ou 10 000 réf. |
| R-L10-6, R-L10-7 | suivi lu comme performance ; absence d'alerte lue comme santé | faible à moyenne | textes explicites, effectifs publiés | contenu | — |
| R-L10-8 | volume du journal | faible | archivage vérifié | contenu | — |
| R-L10-9 | Z1 visible dans l'onglet Prévisions (M04) | faible | hors M05 | ouvert | M06 (UX) |
| R-L10-10 | STK-14, 15, 18, 21 : profils sans politique recommandable | élevée pour ces profils | B / C, « aucune politique n'est qualifiée » hors supermarché | ouvert | protocoles dédiés |
| R-L10-13 | cache de reconstitution relu à tort | faible | clé complète | contenu | — |
| R-L10-14 | verdicts du moteur simplifié lus comme validation du produit | moyenne | P-SIMPLIFIÉ et P-RÉEL séparés ; synthèse §1 | contenu | — |
| R-C-4 | **Exposition publique** : SEC-06 et SEC-07 (M02) ouverts | élevée | développement local seulement | ouvert | hors M05 |
