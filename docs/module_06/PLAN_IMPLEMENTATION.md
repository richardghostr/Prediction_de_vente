# M06 — Plan d'implémentation (L00 à L11)

**Statut** (28/12/2026) : L00 (`21587f4`), L01 (`1777013`) et L02 (`a4b95c5`) livrés et validés par le propriétaire ; direction Horizon Pilotage adoptée (D-M06-01). L03 (`8a50989`) validé par le propriétaire le 29/12/2026. L04 (`e2bbf90`) validé par le propriétaire le 29/12/2026. L05 (`9687d70`) validé sous réserves par le propriétaire. **L06 livré (31/12/2026), en attente de validation** (`RAPPORT_L06.md`) ; aucun bundler introduit (gain obtenu par `import()` natif, D-M06-66). L07 et suivants : non autorisés.

## 1. Options technologiques (audit technique frontend)

Point de départ :
- JS natif en modules ES, sans build, environ 6 000 lignes ;
- CSP stricte `script-src 'self'`, sans script en ligne ;
- tests navigateur par CDP, sans npm ;
- ECharts fourni dans le dépôt ;
- un seul venv Python ; aucune chaîne Node en production.

| Critère | A. Moderniser sur place | B. Migration progressive (**recommandée**) | C. React + TypeScript + Vite |
|---|---|---|---|
| Principe | même pile ; découpage en composants, CSS par jetons, nettoyage des écouteurs | même pile au départ ; composants et vues réécrits un par un derrière la même coque. Vérification de types par JSDoc (`// @ts-check`), sans build obligatoire. Option d'un bundler plus tard, sur décision | réécriture complète, build obligatoire |
| Avantages | aucun risque de chaîne, CSP intacte, CI inchangée | progrès mesurable lot par lot, retour arrière par vue, CSP intacte, aucune dépendance de production | écosystème, typage strict, composants riches |
| Limites | dette `innerHTML` traitée lentement ; pas de typage | discipline nécessaire (contrats de composants, tests) | double interface pendant la transition ; nouvelle chaîne npm à auditer (chaîne d'approvisionnement, GitGuardian, licences) |
| Coût | faible à moyen | moyen | élevé (toutes les vues, tous les parcours) |
| Ressources | aucune | aucune en plus (Node déjà utilisé pour les recettes) | `node_modules` (centaines de Mo), build en CI et en local |
| Sécurité | inchangée | inchangée ; `innerHTML` remplacé progressivement par des gabarits échappés | bundle à vérifier (CSP, `eval`, sources tierces) |
| Tests | e2e existants + `node:test` sur les fonctions pures | idem + contrôles automatiques (accessibilité, débordement) | Vitest / Playwright (nouvelles dépendances) |
| Compatibilité M02-M05 | totale | totale ; chaque vue migrée reprend les mêmes appels API | à reprouver intégralement |
| Risque | faible, gain limité | **modéré, maîtrisé** | élevé |

**Recommandation : B**, sans nouvelle dépendance de production (D-M06-02). Un bundler (par exemple esbuild) ne serait introduit qu'en L06, sur décision explicite, et seulement s'il apporte un gain mesuré : poids initial, chargement à la demande d'ECharts.

## 2. Lots

| Lot | Périmètre | Défauts | Dépend de | Critères de sortie | Tests |
|---|---|---|---|---|---|
| **L00** | audit, inventaire, parcours, architecture de l'information, design system, prototypes A/B/C, plans | — | — | livré (ce document) | captures, mesures, CI |
| **L01** | corrections P1 sans refonte : fourchette réelle seulement, exports masqués selon le rôle, formateur d'unités, une échelle par unité, table de messages d'erreur. Correction documentaire L10-10 | UX-01, 02, 03, 04, 07 | validation L00 | 0 P1 ouvert ; aucune régression | unitaires (`node:test`) des formateurs et de la table de messages ; e2e par rôle (lecteur, analyste, administrateur) ; recettes M05 rejouées |
| **L02** | coque et architecture de l'information : navigation par univers, renommages, déplacements, contexte partagé dans l'URL, remise à zéro au changement d'espace ou d'organisation, lien d'évitement, raccourcis générés | UX-08, 09, 14, 17, 19, 20, 25 | L01, D-M06-01 | toutes les anciennes ancres redirigées ; test d'isolation V-ISO-02 vert | e2e navigation, isolation, redirections |
| **L03** | direction artistique : jetons, typographie, identité (connexion comprise), accueil « ce qui compte aujourd'hui », indicateurs calculables seulement, âge des données côté serveur | UX-05, 06, 15, 18 | D-M06-01 | captures avant / après validées par le propriétaire | e2e textes ; captures. **Livré (28/12)** avec les corrections préalables UX-28 (mesure avec tâche réelle), UX-29, UX-32, mobile < 400 px et recherche de magasins au-delà de 2 000 : `RAPPORT_L03.md` |
| **L04** | accessibilité et responsive : graphiques nommés + tableau, cibles, contraste, débordement nul de 320 à 1920 px ; contrôles automatiques en CI | UX-11, 12, 13, 16, 24 | L03 | objectifs de `AUDIT_UX_UI.md` §5 atteints ; tests manuels NVDA consignés | audit automatique (script L00 étendu) ; manuel |
| **L05** | Approvisionner : file de travail, fiche produit unique (ventes, prévision, stock, décision, simulation), suivi depuis la fiche | UX-10, 23 | L02, L04 | parcours P-11 à P-15 sans changement d'onglet ; niveaux A/B/C et motifs inchangés | e2e parcours ; recette M05 L10 |
| **L06** | Piloter : ventes, comparaison de périodes, vues enregistrées, export de la sélection, an dernier si 364 j d'historique ; graphiques chargés à la demande ; nettoyage des écouteurs | UX-21, 22 | L04 | P-07 possible ; JS initial ≤ 150 Ko compressé hors graphiques ; tas stable sur 50 navigations | e2e ; mesures CDP |
| **L07** (livré le 31/12/2026, `RAPPORT_L07.md`) | Prévoir : prévisions par unité, événements à venir, fiabilité des modèles (un nom), préparation et entraînement réunis | — | L02 | P-05, P-06, P-10, P-16 en un seul univers | e2e ; recettes M04 |
| **L08** (livré le 01/01/2027, `RAPPORT_L08.md`) | Données et modèles : imports ventes et stocks unifiés, compléter un fichier, qualité et versions, premier usage | — | L02 | P-03, P-04, P-14, P-17 ; règles M03 inchangées (décisions proposées puis décidées) | e2e ; suite `tests/module03` |
| **L09** (livré le 01/01/2027, `RAPPORT_L09.md`) | Administration et paramètres : membres, espaces, profil, préférences, droits, calendrier, activité. Mot de passe : changement authentifié M02 seulement ; PASSWORD-RESET absent (`DECISION_CAPACITES_ABSENTES_L09.md`) | UX-26 | L02 | aucune protection M02 abaissée | e2e ; suite sécurité |
| **L09-SEC** (livré le 01/01/2027, `RAPPORT_L09_SEC.md`) | Corrections ciblées M02 autorisées : rattachement audité (SEC-A), limitation du changement de mot de passe (SEC-B), révocation d'invitation (SEC-C, schéma v2), liste des espaces (SEC-D, UX-76), finitions de l'administration (SEC-E) | UX-76, UX-81 à 84 | L09 | aucune protection M02 abaissée ; migration additive | unitaires SEC ; e2e ; a11y |
| **L10** | recette globale : non-régression complète, performances, captures finales ; validation avec utilisateurs **si des participants sont disponibles** (sinon signalée « non réalisée ») | — | L05 à L09 | `PLAN_VALIDATION.md` entièrement vert | tous |
| **L11** | clôture : audit, matrice UX, documentation, sauvegarde, intégration conditionnelle (sur décision du propriétaire) | — | L10 | rapport de clôture | CI 6/6 |

## 3. Règles de mise en œuvre

- Une vue migrée à la fois ; l'ancienne reste accessible jusqu'à la validation de la nouvelle.
- Aucun changement d'API serveur pour des raisons d'interface, sauf ajout motivé (par exemple, l'âge des données calculé côté serveur pour UX-18) avec test.
- Toute chaîne visible passe par une source unique : formateurs, table de messages, libellés A/B/C issus de M05.
- Chaque lot : rapport `RAPPORT_LXX.md`, captures avant / après, CI verte, PR brouillon mise à jour.
