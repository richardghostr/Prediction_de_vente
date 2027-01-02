# Module 06 (UX/UI) — index des documents

> **Mise à jour du 02/01/2027.** Les PR #32 et #35 sont fusionnées ; le module est dans `main` (`fc2ec51`). Suite :
> [audit transversal des modules 01 à 06](../audit_transversal/BILAN_MODULES_01_06.md).

État au 02/01/2027 : lots L00 à L10 livrés sur la branche `feature/module-06-ux-ui` (PR brouillon #32) et ses
branches de lot ; L10, L10-BIS et L11 (dernier lot) sur `feature/m06-l10` (PR brouillon #35), SHA applicatif
final `45c9356`. Clôture conditionnelle proposée, décision d'intégration au propriétaire. Point d'entrée conseillé :
`RAPPORT_CLOTURE_MODULE_06.md`, puis `RAPPORT_L11.md`, `MATRICE_VALIDATION_MODULE_06.md` et `MATRICE_CLOTURE_UX.md`.

## État et décisions

| Document | Rôle |
|---|---|
| `RAPPORT_CLOTURE_MODULE_06.md` | Clôture du module : livrables, validation, réserves, intégration |
| `RAPPORT_L11.md` | Dernier rapport de lot : finitions, audit final, recettes, verdicts séparés (20 points) |
| `MATRICE_VALIDATION_MODULE_06.md` | Critères V-* du plan au SHA final, limites de la validation |
| `MATRICE_CLOTURE_UX.md` | Statut final de UX-01 à UX-139 (générée depuis le registre) |
| `RAPPORT_L10_BIS.md` | Finitions L10-BIS, mémoire, UX-59, recettes rejouées, conditions de L11 |
| `RAPPORT_L10.md` | Recette globale L10, verdicts, défauts ouverts, avis sur L11 |
| `MATRICE_RECETTE_GLOBALE.md` | Recettes, suites et audits rattachés au SHA candidat |
| `REGISTRE_DEFAUTS_UX.md` | Tous les défauts UX-01 … UX-139, statut et preuve |
| `DECISIONS_ARCHITECTURE.md` | Décisions D-M06-… |
| `PLAN_IMPLEMENTATION.md`, `PLAN_VALIDATION.md` | Plan des lots et critères de validation (V-…) |
| `DECISION_CAPACITES_ABSENTES_L09.md` | Capacités absentes, déclarées comme telles |

## Rapports de lot

`RAPPORT_L00.md` (audit) · `RAPPORT_L01.md` · `RAPPORT_L02.md` (coque, navigation) · `RAPPORT_L03.md` (design
system, Synthèse) · `RAPPORT_L04.md` (accessibilité, responsive) · `RAPPORT_L05.md` (Approvisionner) ·
`RAPPORT_L06.md` (analyses des ventes) · `RAPPORT_L07.md` (Prévoir) · `RAPPORT_L08.md` (données, imports) ·
`RAPPORT_L09.md` (compte, administration) · `RAPPORT_L09_SEC.md` (corrections M02 ciblées) · `RAPPORT_L09_BIS.md`
(référentiel produits) · `RAPPORT_L10.md` · `RAPPORT_L10_BIS.md` · `RAPPORT_L11.md`.

## Audit final L10

| Document | Sous-lot |
|---|---|
| `AUDIT_PRODUIT_FINAL.md` | L10-A matrice des fonctionnalités, L10-B revue des pages, L10-C esthétique |
| `MATRICE_PARCOURS_METIER.md` | L10-D entreprises A-H et personas (simulations) |
| `MATRICE_COHERENCE_DONNEES.md` | L10-G cohérence des chiffres et graphiques |
| `MATRICE_DROITS_ET_ISOLATION.md` | droits, isolation, sécurité |
| `PROTOCOLE_PERFORMANCE_L10.md`, `RESULTATS_PERFORMANCE_L10.md` | L10-H protocole gelé puis résultats |
| `BILAN_ACCESSIBILITE_L10.md` | L10-I audits automatiques, procédure lecteur d'écran |
| `PROTOCOLE_TEST_UTILISATEURS.md` | L10-N protocole préparé, non exécuté |
| `revue_finale/` (`index.html`, `GALERIE_OUVERTURE.md`) | L10-M galerie hors ligne, 128 captures |

## Contrats

`CONTRAT_INTERFACE_PREVISIONS.md` · `CONTRAT_INTERFACE_DONNEES.md` · `CONTRAT_INTERFACE_ADMINISTRATION.md` ·
`CONTRAT_ANALYSES_COMMERCIALES.md` · `CONTRAT_CLASSIFICATIONS_COMMERCIALES.md` · `CONTRAT_REFERENTIEL_PRODUITS.md`.

## Conception et guides

`DESIGN_SYSTEM.md` (appliqué) · `DESIGN_SYSTEM_PROPOSE.md` (L00) · `ARCHITECTURE_FRONTEND_CIBLE.md` ·
`ARCHITECTURE_INFORMATION.md` · `PARCOURS_UTILISATEURS.md` · `GUIDE_UTILISATEUR.md` · `GUIDE_REFERENTIEL_PRODUITS.md`.

## Mesures, matrices et notes antérieures

`MATRICE_ACCESSIBILITE.md` (L04) · `MATRICE_TESTS_REFERENTIEL.md` · `PROTOCOLE_PERF_L09_BIS.md` ·
`RESULTATS_PERF_L09_BIS.md` · `SCENARIOS_L08_A_E.md` · `INVENTAIRE_FRONTEND.md` · `INVENTAIRE_ECRITURES_M02.md` ·
`MIGRATION_IDENTITE_V2.md` · `NOTE_L09_BIS.md` · `NOTE_PASSWORD_RESET.md` · `AUDIT_UX_UI.md` (L00).

## Finitions L10-BIS

| Document | Lot |
|---|---|
| `AUDIT_VISUEL_L10_BIS.md` | §2 audit des 32 vues, lots A-F |
| `PROTOCOLE_MEMOIRE_L10_BIS.md` (gelé avant mesure), `RESULTATS_MEMOIRE_L10_BIS.json` | G — UX-101 |
| `ETUDE_UX59_L10_BIS.md`, `RESULTATS_UX59_L10_BIS.json` | H — UX-59 |
| `GRAINES_RECETTE_M06.md` | I — graines de recette 60601-60610 réservées avant usage |
| `DEMONSTRATION_AUTONOME.md` | I, J — démonstration sur le scénario commercial synthétique |
| `revue_l10_bis/index.html` | K — galerie avant / après et scénario commercial, hors ligne |

## Audit final et intégration L11

| Document | Rôle |
|---|---|
| `AUDIT_SECURITE_ET_COMPATIBILITE.md` | Protections M02, routes ajoutées, isolation, sessions, non-régression M03-M05 |
| `BILAN_PERFORMANCES_MODULE_06.md` | Critères V-PERF, dernières mesures |
| `PROCEDURE_INTEGRATION_ET_RESTAURATION.md` | Fusion future de #32, sauvegarde à froid, migration v2, retour arrière, répétition |
| `NOTE_OPTIMISATION_M03_UX59.md` | UX-59 proposé au module 03, sans gain annoncé |
| `GUIDE_UTILISATEUR.md`, `GUIDE_ADMINISTRATEUR.md` | Guides à jour (CA, recommandations périmées, rôles, sauvegardes) |
| `REGISTRE_RISQUES.md`, `TRANSMISSION_MODULE_07.md` | Risques R-M06-1 à 10 ; transmission au module 07 |
| `revue_l11/index.html` | Galerie finale sur `45c9356` (148 captures, trois parcours sans son), `LISEZ-MOI.txt` |
