# Module 04 — Rapport de consolidation finale (L11-BIS à L14, préparation de L15)

Date : 26/12/2026. Mission du propriétaire : « Consolidation finale du module 04 » (25/12/2026). Branche
`feature/module-04-data-science`, PR brouillon #28 (non fusionnée).

Le travail est **documenté, implémenté et testé** sur des données synthétiques de développement. Il n'est
**pas validé** sur un jeu final : L15 est préparée, non exécutée.

## 1. SHA initial et final

- **SHA initial** : `68266a0` (rapport L11 : 7/9, NO GO).
- **SHA final** : voir l'addendum en fin de document. Le code et les tests sont figés à `9c9adae` ; les
  commits suivants ne portent que sur la documentation.
- **Résultat L11 historique inchangé** : 7/9, C2 (`saison_tendance` « long », rapport 1,053) et C5
  (intervalles « court » en abstention) non satisfaits, NO GO. JSON et sceau L11 non modifiés. Les graines
  91001 à 91005 n'ont été ni relues, ni rejouées, ni utilisées.

| Lot | Commits | Rapport |
|---|---|---|
| L11-BIS | `34d4430` (protocole), `71e5252` (repro.), `48188e4` (corr.), `8c403f2`, `e699e79`, `26e323a` | `RAPPORT_L11_BIS.md` |
| L12 | `8e250c1` (repro. ML-49), `758ba77` (corr.), `5bf93a6` (protocole), `93ea27f`, `55de8cc` (Z1), `3b5319f` | `RAPPORT_L12.md`, `ROBUSTESSE_METIER.md` |
| L13 | `ec9adc7` (repro.), `43fc3d1` (corr.), `09160df`, `107291d` | `RAPPORT_L13.md`, `CONTRAT_SURVEILLANCE.md`, `GUIDE_LECTURE_PERFORMANCE.md` |
| L14 | `35fa2cd` (repro. ML-52), `0fe2196` (corr.), `7732dfa`, `9c9adae` | `RAPPORT_L14.md` et 4 documents |
| L15 (préparation) | `69cc1dc`, `9c9adae` | `PROTOCOLE_L15.md` |

## 2. Fonctionnalités auditées

| Domaine | Fichiers audités |
|---|---|
| Étalonnage des intervalles | `train.calibration_tables`, `uncertainty` |
| Runner L11 | `interval_summary`, pinball |
| Sélection et routage | `saison_tendance` |
| Repli et démarrage à froid | `fallback.resolve` |
| Séries nulles et intermittentes | — |
| Ruptures de régime et promotions | — |
| Suivi des prévisions et règle d'alerte | `tracking` |
| Fiche explicative | `explain` |
| Page Fiabilité | `models.js` |
| Résilience du journal, compatibilité des artefacts | — |
| Performance des trois moteurs | — |

## 3. Défauts reproduits avant correction

Chaque défaut a été reproduit en xfail strict, avec un échec constaté sur le code d'avant.

| Id | Gravité | Défaut | Reproduction |
|---|---|---|---|
| ML-47 | P3 | Statut d'étalonnage « évalué » alors qu'aucun niveau n'est étalonné | `71e5252` |
| ML-48 | P3 | Pinball du runner calculée sur des populations différentes selon le niveau (sans effet sur L11) | `71e5252` |
| ML-49 | P2 | Repli « même produit » sans contrôle des unités | `8e250c1` |
| ML-50 | P2 | Prévision passée reconstruite avec des données corrigées après coup : 1 579,7 rejoué contre 289,9 émis | `ec9adc7` |
| ML-51 | P2 | Alerte sur une semaine indéfinie ou sur moins de 50 valeurs | `ec9adc7` |
| ML-52 | P3 | Métadonnée d'émission illisible ignorée sans être comptée | `35fa2cd` |

## 4. Corrections confirmées

Les six défauts sont **résolus** : le marqueur a été retiré et le registre mis à jour dans le commit de
correction. Défauts de la validation finale toujours ouverts : **ML-45** et **ML-46**.

## 5. Méthodes retenues et rejetées

Toutes ont été décidées par une règle pré-enregistrée, sur des graines de développement séparées en A
(ajustement) et B (vérification).

| Méthode | Décision | Raison | Décision n° |
|---|---|---|---|
| ML-45 V1 `partage`, V2 `anterieur` | rejetées (options disponibles, défaut inchangé) | Couverture 80 % de 86,3 % et 86,2 % > 85 % | D-M04-81 |
| ML-46 C1 (combinaison 1/WAPE) | rejetée | +1,1 % sur A ; B −0,9 % ; `aberrations` +4,3 % | D-M04-82 |
| ML-46 C2 (routage par classe), B1 (tendance amortie) | rejetées | +0,3 % non systématique ; −23 % | D-M04-82 |
| **Z1** (56 jours observés tous nuls → 0) | **retenue, active par défaut** | Faux positifs de 67 % à 0 % sur A, 0 ligne touchée ailleurs, confirmée sur B | D-M04-83 |
| H1 (probabilité × taille) | rejetée | Gain < 3 % (intermittent +1,1 %) | D-M04-84 |
| Niveau relatif au magasin, adaptation aux ruptures, modèle de simulation de promotions | rejetés | Non mesurables, ou aucun gain ≥ 5 % sans dégradation | D-M04-84 |
| **Journal des prévisions émises** | **retenu** | ML-50 | D-M04-85 |
| **Garde-fous d'alerte** (seuils inchangés) | **retenus** | ML-51 ; fausses alertes à 4 séries : de 13 % à 6,5 % | D-M04-86 |

## 6. Avant et après

Aucune mesure « après » n'existe sur un jeu final. Les comparaisons ci-dessous portent sur le développement.

| Mesure | Avant | Après | Source |
|---|---|---|---|
| Séries toujours nulles prévues positives | 67 % (A), 100 % par graine LightGBM | 0 % | `RAPPORT_L12` §3 |
| Pièces détachées, MAE sur 63 lignes Z1 | 0,251 | 0,245 | idem |
| Fausses alertes de suivi, 4 séries stables | 13,0 % | 6,5 % | `benchmark/l13_alertes.json` |
| Prévision passée jugée après correction | rejouée sur données corrigées | prévision émise et réels initiaux | `test_m04_l13_monitoring.py` |
| Durée totale sur « long » | 191,7 s (L11) | 196,3 s, dans le bruit (L00 : 109,3 s) | `REVUE_PERFORMANCE_L14.md` |
| Pic mémoire sur « long » | 362,8 Mio | 363,6 Mio | idem |

## 7. Par profil et par horizon

Sur le développement, `saison_tendance` donne un rapport à la meilleure baseline de 1,019 (A) et 0,967 (B),
de 0,93 à 1,09 selon la graine (L11-BIS).

Campagne de 8 scénarios métier (L12, `ROBUSTESSE_METIER.md`) :
- ETS ou LightGBM battent la meilleure baseline sur l'alimentaire, le saisonnier, l'e-commerce, les promotions
  et le réseau ;
- `weekday_mean` est meilleure sur les pièces détachées : weekly_WAPE > 100 % pour tous les modèles, prévoir
  le jour n'y a pas de sens ;
- les historiques courts et les interruptions retiennent `weekday_mean`.

Horizons : la qualification par horizon est inchangée depuis L08. Au-delà de l'horizon évalué, la prévision
est marquée « non évalué ».

## 8. Étalonnage et historique court

- **De 140 à 364 jours**, une seule origine d'étalonnage, donc abstention (ML-45 ouvert). Les deux variantes
  sur-couvrent.
- **À partir de 365 jours** : couverture 80 % de 85,7 % ; à 730 jours, 86,5 % (A) et 84,3 % (B). Elle est
  légèrement au-dessus de la cible, dans la tolérance.
- **Statut** : ML-47 garantit que le statut publié reflète les niveaux réellement étalonnés.
- **Scénarios L12** : sous-couverture e-commerce (74,6 % à 80 %) ; 95 % non étalonné quand l'effectif est
  inférieur à 200 (publié).

## 9. Explicabilité et surveillance

- **Journal immuable des prévisions émises** : réels initiaux et réels corrigés ; semaines « émise » ou
  « rejouée ».
- **Règle d'alerte** : semaines indéfinies exclues et comptées, couverture seulement à partir de 50 valeurs,
  aucun réentraînement automatique.
- **Fiche « Suivi depuis la mise en service »**, avec émissions illisibles signalées (ML-52).
- **Règle Z1** décrite comme une règle, pas comme un repli.
- **Lecture** : ni score de confiance, ni 1 − WAPE, ni LLM.
- **Limite publiée** : une hausse durable est mal détectée (SUIVI-HAUSSE).
- **Documents** : `CONTRAT_SURVEILLANCE.md`, `GUIDE_LECTURE_PERFORMANCE.md`.

## 10. Ressources

- **Banc L14** : consolidé ≈ L11, ×1,8 par rapport à L00. Mémoire de 364 Mio (« long ») et 239 Mio
  (« court »).
- **Prévision à 90 jours** : 4,6 s pour 40 séries.
- **Journal** : 54 octets par ligne, soit 250 à 550 Mo par an pour 1 000 séries, sans purge (risque
  JOURNAL-TAILLE).
- **Conduite des mesures** : un traitement lourd à la fois, RAM libre ≥ 2 Gio vérifiée, threads bornés,
  aucun processus résiduel.
- **Écarts aux budgets** : les budgets indicatifs ont été dépassés en L13 et L14, à cause de la durée de la
  suite Windows (environ 15 à 17 min) et du banc des trois moteurs (environ 15 min).

## 11. Tests et CI

| Ensemble | Résultat | Journal / run |
|---|---|---|
| Ciblés M04, suivi, web (L13) | 481 réussis | 288 |
| Résilience et registre (L14) | 35 réussis après correction ; 2 xfail avant | — |
| Runner L15 | 12 réussis ; essai `--jeu dev` (« court ») de bout en bout | 295 |
| Recette E2E | HTTP 81/81, navigateur 35/35 | 293 |
| Suite complète (9c9adae) | **1 879 réussis, 10 ignorés, 0 échec, 0 xfail** (14 min 49 s) | 294 |
| Lint bloquant | 0 | — |

CI GitHub (Linux 3.11 et Windows), succès sur `5bf93a6`, `26e323a`, `55de8cc`, `3b5319f`, `43fc3d1`,
`69cc1dc` et `35fa2cd`. Les suivantes sont dans l'addendum.

## 12. Compatibilité M01 à M03

Formats étendus sans rien retirer. Aucune route ajoutée. Aucune protection M02 modifiée ; le suivi est isolé
par organisation (404, testé). Le contrat M03 est inchangé. Les artefacts d'avant L12 et L13 sont lus sans
migration (`COMPATIBILITE_L14.md`). Réserves SEC-06, SEC-07, ING-16 et ING-24 maintenues.

## 13. Limites non résolues

Registre complet : `REGISTRE_RISQUES.md`.

| Gravité | Limites |
|---|---|
| P1 | ML-45 ; GEN-REEL (aucune donnée réelle) ; SEC-06 et SEC-07 |
| P2 | ML-46 ; INTERM ; UNITES-VAL ; ECOM ; SUIVI-HAUSSE ; JOURNAL-TAILLE ; COURT |
| P3 | SUIVI-GLOBAL ; JOURNAL-COURSE ; LATENCE-90 ; RESS |

Ailleurs :
- défaut cosmétique du titre « Comprendre ces prévisions » sur mobile ;
- recette graphique manuelle non réalisée (facultative).

## 14. Préparation de L15

L15 est **prête, non exécutée**. Aucune donnée finale n'a été générée.

- **Protocole** : `PROTOCOLE_L15.md`. Il conserve les 9 critères, leurs seuils et les arbitrages a-i. Il
  utilise 3 références (L00 `3b1f1b7`, M04 L11 `e898445`, consolidé), des indicateurs complémentaires
  définis avant mesure, et dit à l'avance ce qu'on peut attendre (§5).
- **Runner** : `tests/validation/runner_m04_l15.py`. Il réutilise les fonctions du runner L11 et n'en
  recopie aucune.
  - Graines : 5 nouvelles graines tirées avec `secrets` à l'ouverture, hors de l'ensemble des graines
    connues.
  - Sceau : `l15_ouverture.json`, écrit avant toute génération.
  - Refus : sans `HORIZON_M04_L15_AUTORISE` ni autorisation écrite, si le sceau existe déjà, si l'arbre
    est modifié, ou si l'empreinte du générateur a changé (empreinte figée, générateur inchangé).
  - Extraction de `e898445` par `git archive`.
  - Rapport automatique JSON et Markdown, avec un verdict mécanique.
- **Tests** : `test_m04_l15_runner.py`, 12 tests (refus, empreinte, graines, sceau avant génération, absence
  des graines finales, seuils gelés, rapport).
- **Essai technique `--jeu dev`**, entreprise « court », graine de développement 20261225, SHA `5dc26fe`,
  journal 295. Il a tourné de bout en bout en 64 s : trois moteurs, sous-processus, analyse, indicateurs
  complémentaires, JSON et rapport Markdown. Verdict mécanique : « aucune conclusion ». Les statuts des
  critères n'ont pas de sens sur une seule graine et une seule entreprise ; C7 n'est pas vérifiable sans
  « long ». Preuves : `benchmark/l15_essai_technique_dev_court.json` et `.md`.
- **Durée estimée de L15** : environ 50 min. Commande : `PROTOCOLE_L15.md` §7.

## 15. Décisions attendues du propriétaire

1. **ML-45**. Choisir entre :
   - une règle dédiée pour l'historique court, par exemple accepter une sur-couverture bornée, ou une
     variante qui reste à définir et à pré-enregistrer ;
   - l'abstention assumée : C5 restera alors non satisfait en L15.
2. **ML-46**. Accepter qu'il soit jugé tel quel par L15, sans nouvel ajustement.
3. **Z1**. Confirmer qu'elle reste active par défaut, avec désactivation possible par espace
   (`forecasting.zero_rule: false`).
4. **Unités en validation (UNITES-VAL)**. Décider d'un lot dédié pour rattacher les unités aux tables de
   validation.
5. **Rétention du journal (JOURNAL-TAILLE)** et **règle de détection d'une hausse (SUIVI-HAUSSE)**.
6. **Autoriser L15**. Il faudra un message daté donnant le texte de l'autorisation et
   `HORIZON_M04_L15_AUTORISE=1`. Rien n'est lancé sans lui.
7. Inchangé : fusion de la PR #28, exposition publique (bloquée par SEC-06 et SEC-07) et module 05 restent
   non autorisés.

## Addendum (tests finaux et CI)

- **SHA final** : le commit de cet addendum, qui suit `5dc26fe`. Seule la documentation change après
  `9c9adae`.
- **Suite complète locale** à `9c9adae` : 1 879 réussis, 10 ignorés, 0 échec, 0 xfail, en 14 min 49 s
  (journal 294).
- **CI GitHub**, Linux 3.11 et Windows :

| Commit | Run | Résultat |
|---|---|---|
| `9c9adae` | 51870491788 | **succès** |
| `5dc26fe` | 51872387847 | **succès** |
| `7732dfa` | 51869669012, 1er passage | échec, test M03 sensible au temps |
| `7732dfa` | 51869669012, relance du job | **succès** : test instable confirmé, non modifié, risque CI-TEMPS-M03 |

- **Nettoyage** : `horizon-clean.bat -Mode Execute` a libéré 240,1 Mo de dossiers QA et de caches dont
  l'appartenance est prouvée. L'outil a conservé deux dossiers, `%TEMP%\horizon-qa-l14-e2e` et
  `%TEMP%\horizon-qa-l14-e2e2`, parce qu'ils contiennent une base SQLite de sécurité synthétique. Aucune
  suppression manuelle n'a été faite.
- **Processus** : aucun processus Horizon, Edge ou de QA actif à la fin.
