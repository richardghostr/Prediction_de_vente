# M06-L10 — recette globale, consolidation et excellence produit (01/01/2027)

Étiquettes : [I] implémenté, [T] testé, [M] mesuré, [O] observé visuellement, [F] démontré sur données
synthétiques, [NV] non vérifié. Les personas sont des **simulations automatiques**, pas de vrais utilisateurs ; leurs
durées sont des durées de script, pas des temps humains. Aucune fusion dans `main`, aucun déploiement, aucune
graine réservée, aucune validation finale rouverte, aucun verdict M04 / M05 modifié. **L11 non commencé.**

## 1. SHA

| Rôle | SHA |
|---|---|
| Initial (branche `feature/m06-l10` créée sur la fusion de #34) | `4a6f816` |
| Premier candidat | `3faa04a` |
| Deuxième candidat (UX-110 à 112, révélés par la recette globale) | `46ed504` |
| **Candidat final du code applicatif** (UX-113, révélé par V-NR-03) | **`2e3b575`** |
| Corrections de recettes seules, code applicatif inchangé | `eb22d72` (L09-SEC C7), `1a57652` (transversale L09, pagination) |
| Commits documentaires (matrices, rapport, galerie) | postérieurs à `1a57652`, identifiés dans la PR #35 ; aucun fichier exécuté par l'application |

Aucun fichier Python n'a changé entre `3faa04a` et `1a57652`.

## 2. PR et CI

- PR brouillon **#35** `feature/m06-l10` → `feature/module-06-ux-ui` (ouverte, non fusionnée). PR de module **#32**
  (brouillon, non fusionnée, cible `main` : aucune fusion demandée).
- CI (`ci.yml`, 6 jobs : test Linux 3.11, ui-a11y, windows-training, windows-qa-script, windows-import-worker 3.11 et
  3.14) : `3faa04a` **6/6** (run 53175364630) ; `46ed504` **6/6** (53186826929) ; `2e3b575` **6/6** (53191598567) ;
  dernier SHA poussé : voir la description de #35.

## 3. Intégration de #34

PR #34 (L09-BIS, `d18c365`) fusionnée **uniquement** dans `feature/module-06-ux-ui` (`4a6f816`), comme autorisé.
Rien d'autre n'a été fusionné.

## 4. Fonctionnalités (L10-A, L10-B)

Matrice complète prévue / implémentée / accessible / testée / démontrée / mesurée : `AUDIT_PRODUIT_FINAL.md` §1.
Aucune fonctionnalité supprimée. Capacités absentes déclarées comme telles dans l'interface
(`DECISION_CAPACITES_ABSENTES_L09.md`). Revue page par page et 12 questions d'audit (reconstituées, signalées comme
telles) : `AUDIT_PRODUIT_FINAL.md` §2.

## 5. Esthétique (L10-C)

Identité Horizon Pilotage conservée (symbole, Inter locale, barre latérale sombre, vert pétrole, couleurs
sémantiques, thèmes clair et sombre) [O]. Aucun décor, emoji ni effet ajouté. Six doublons CSS fusionnés ; la zone de
dépôt utilise le jeton de mouvement `--t-fast` ; `DESIGN_SYSTEM.md` §8 [I][T].

## 6. Personas (L10-D)

8 entreprises synthétiques (A-H) × 7 personas = 56 parcours par vrais clics (`tests/e2e/personas_m06_l10.mjs`, sur
`3faa04a`) : 0 erreur JS, 0 contexte absent, **0 impasse muette**, 0 action d'écriture visible pour le lecteur [F].
Impasses expliquées : entreprises sans ventes (D, H), sans stock (B, D, G, H), sans référentiel (B, C, E, F).
Défauts trouvés et corrigés : UX-107 (lecteur invité à importer / préparer), UX-108 (filtres disparus sans
explication). Détail : `MATRICE_PARCOURS_METIER.md`.

## 7. Continuité (L10-E)

Navigations rapides et réponses désordonnées (UX-99 : vue chargée à la demande rendue après le départ), cache borné
(UX-100), retour / avance / rechargement / lien direct / deux onglets, changement d'espace et d'organisation,
session perdue, rôle modifié : recette L10 E1-E6, L03-session, L09-SEC [T]. UX-111 : au chargement d'une page, le
focus reste au début du document ; le déplacement du focus vers le contenu (UX-74) ne vaut que pour les navigations
internes [T].

## 8. Filtres par classification (L10-F)

Filtres rayon / famille / catégorie / marque dans Prévisions, Produits à suivre et Analyses, sans aucun modèle,
prévision, seuil, recommandation, niveau A/B/C ni politique modifié (filtrage d'affichage des séries publiées) [I][T] ;
masques calculés une fois (UX-104, cache borné `_class_maps`) [M] ; absence de référentiel expliquée (UX-108) [T].
Tests : `test_m06_l10_class_filters.py` 6/6, `class_filter.test.mjs`, recette L10 F1-F5.

## 9. Cohérence des données (L10-G)

`MATRICE_COHERENCE_DONNEES.md` : aucune addition de quantiles, inconnu jamais affiché comme zéro, simulation jamais
présentée comme économie, niveau A jamais assimilé à une validation commerciale [T][O]. Corrigés pendant la recette :
UX-110 (mention « sans cause établie » rétablie dans la synthèse des analyses), UX-113 (chaque ligne du CA prévu nomme
sa devise ; « devise non précisée » jamais muette ; en-tête « Prévision » = prévision ponctuelle, pas la médiane).
Écart restant : même quantité arrondie 79,75 kg / 79,8 kg selon la page (UX-109, P3).

## 10. Performance avant / après (L10-H)

Protocole gelé avant toute optimisation (`PROTOCOLE_PERFORMANCE_L10.md`, `ac9f5a3`, addendum `60d2f24`) ; aucun seuil
modifié. `RESULTATS_PERFORMANCE_L10.md` [M] :

| Mesure | Avant | Après | Seuil | Verdict |
|---|---|---|---|---|
| Page prête p95, pire page, supermarché | — | 217 ms | ≤ 400 ms | tenu |
| Page prête p95, 50 000 références | 479 ms (Produits à suivre) | 331 ms (Analyses) ; Produits à suivre 113 ms | ≤ 400 ms | tenu après UX-104 |
| JS initial hors graphiques (gzip) | — | 80,3 Kio | ≤ 150 Ko | tenu |
| Recherche référentiel 50 000 (UX-92), p95 | 293 / 343 ms | 180-191 ms | < 300 ms | tenu |
| `facets=1`, p50 | 243 ms | 59 ms | — | — |
| Tas JS après 50 / 100 navigations | — | +60,8 % / +68,7 % | ± 10 % | **non tenu** (UX-101) |

UX-101 : croissance attribuée par instantanés au code machine de V8 (+1,99 Mio sur +2,33) ; hypothèse « cache »
réfutée par la mesure ; un changement de protocole a été proposé mais n'a pas été appliqué.

## 11. Accessibilité (L10-I)

Audit automatique complet (Edge, 666 configurations) : négatif **13/13**, application **49/49**, **0 constat** ; audit
rapide Chrome (242 configurations, même moteur Blink) : 13/13, 49/49, 0 constat [T]. Régression UX-111 (lien
d'évitement sauté à la première tabulation) trouvée par la recette globale et corrigée. **Aucun lecteur d'écran
utilisé** (aucune installation sans autorisation) : procédure manuelle en 7 étapes, réserve. Firefox et Safari non
testés. **Aucune conformité WCAG revendiquée.** `BILAN_ACCESSIBILITE_L10.md`.

## 12. Sécurité

Aucune protection M02 abaissée (autorisation, CSRF, CSP sans gestionnaire en ligne, sessions, limites, quotas) ;
`vercel.json` inchangé ; serveur seul juge (403 / 404) ; isolation A/B, lecteur sans écriture ni export, dernier
administrateur protégé [T]. M02 ciblé 36/36 ; recettes L09-SEC 11/11, transversale L09-SEC 7/7.
`MATRICE_DROITS_ET_ISOLATION.md`.

## 13. Robustesse (L10-J, L10-K)

États dégradés : réseau lent, hors ligne, session perdue, lecteur, accès refusé, import long (recette L10 J1-J6, H1-H2)
[T]. Les erreurs de lecture ne sont jamais masquées en succès ni en liste vide : UX-105 (Vos données), **UX-112**
(Historique et versions, Fiabilité des modèles). L10-K : intermittence de `test_background_compute_over_http` causée
par une course sur l'état de la tâche ; corrigée à la source (`compute_job.status`, `7f58b87`) avec un test de course,
sans relance, délai ni assertion affaiblie.

## 14. Tests

Sur le code du candidat final : 19 recettes M06 **474/474** (+ transversale L09 17/17 étapes après correction de la
recette) ; recettes M04 **81/81** HTTP et **35/35** navigateur, M03 **144/144** et **60/60** (comptes neufs) ;
M06 Python 249 ; interface `node:test` 127/127 ; flake8 bloquant 0 ; CI 6/6. Sur `3faa04a` (Python identique) :
M02 36, M03 1 005, M04 551, M05 521 + **12 échecs locaux** dus au garde-fou de RAM des runners L11 (passés en CI).
Suite Python complète locale **non concluante** (un essai invalide, un essai interrompu) : couverte par la CI.
Détail nominatif : `MATRICE_RECETTE_GLOBALE.md`.

## 15. Galerie (L10-M)

`docs/module_06/revue_finale/` : 128 captures WebP sur `2e3b575` (32 vues × ordinateur / mobile × clair / sombre),
0 erreur JS, `index.html` hors ligne (regroupement par univers, 12 avant / après, 3 démonstrations en **séquences de
captures**, pas des vidéos). Aucune donnée personnelle, aucun jeton, aucun lien d'invitation, aucun chemin local
(contrôlé). Ouverture : `revue_finale/GALERIE_OUVERTURE.md`. Validation graphique par le propriétaire facultative, non
réalisée.

## 16. Défauts corrigés en L10

UX-92, UX-99 (P1), UX-100, UX-102, UX-103, UX-104, UX-105, UX-106, UX-107, UX-108, **UX-110, UX-111, UX-112, UX-113**
(les quatre derniers révélés par la recette globale et V-NR-03). Détail : `REGISTRE_DEFAUTS_UX.md`.

## 17. Défauts ouverts (liste exhaustive du registre UX)

| ID | Gravité | Objet | Motif |
|---|---|---|---|
| UX-101 | P2 | Tas JS +61 % / +69 % après 50 / 100 navigations (V-PERF-01c) | cause localisée (code machine V8), aucune correction démontrée ; changement de protocole proposé, non appliqué |
| UX-59 | réserve | Première ouverture des analyses à 10 000 références ≈ 4 s (lecture de la version) | coût dans la lecture M03 ; à chaud sous les cibles |
| UX-109 | P3 | Troncatures (listes à 390 px, carte CA des analyses), 79,75 / 79,8 kg | non bloquant |
| UX-114 | P3 | Date ISO dans la raison d'une correspondance mémorisée (import) | texte du moteur d'ingestion, en lecture seule pour M06 |

Aucun P0 ni P1 ouvert. Réserves hors registre UX : V-NR-02 (recettes navigateur M05 non rejouables, graine 50599
interdite), V-A11Y-02 (lecteur d'écran), V-UX-01 (aucun participant réel).

## 18. Limites

Données exclusivement synthétiques ; un seul poste Windows (≈ 16 Go, souvent < 2 Go libres) ; un seul moteur de
navigateur (Blink) ; aucun lecteur d'écran ; aucune séance avec de vrais utilisateurs (protocole prêt,
`PROTOCOLE_TEST_UTILISATEURS.md`, personne contactée) ; personas = scripts ; recettes M05 navigateur non rejouées ;
suite Python complète locale non concluante (CI seule) ; galerie non validée par le propriétaire.

## 19. Critères du plan (`PLAN_VALIDATION.md` §3)

| Critère | État |
|---|---|
| Aucun P0 ni P1 ouvert | **atteint** |
| V-NR, V-ROLE, V-ISO, V-SEC, V-DATA verts | **atteint**, sauf V-NR-02 en réserve (graine interdite) |
| Objectifs A11Y et RESP | **automatiques atteints** ; manuel partiel (pas de lecteur d'écran) |
| V-PERF tenu | **non** (tas, UX-101) |
| Écarts inscrits au registre | **atteint** |

## 20. Avis sur L11

L10 est livré sur un candidat dont toutes les recettes, suites ciblées et la CI sont vertes ; les régressions trouvées
par la recette globale (UX-110 à 113) sont corrigées, et aucun P0 / P1 n'est ouvert. Deux points empêchent une clôture
sans réserve : V-PERF-01c (UX-101) non tenu, et l'absence de validation humaine (lecteur d'écran, vrais
utilisateurs). Avis : **L11 peut être engagé** si son objet est la clôture conditionnelle du module (décision sur
UX-101 et sur le protocole de mesure du tas, séances utilisateurs si le propriétaire les organise, préparation de
l'intégration). Il ne doit pas l'être pour viser une exposition publique tant que SEC-06 / SEC-07 restent ouverts.
L11 reste soumis à l'autorisation explicite du propriétaire.

### Verdicts séparés

| Axe | Verdict |
|---|---|
| Intégrité fonctionnelle | **satisfaisante** [T] |
| Cohérence visuelle | **satisfaisante**, réserve UX-109 (P3) [O] |
| Ergonomie | **satisfaisante sur simulations** ; non validée par de vrais utilisateurs [F] |
| Accessibilité | **automatique : 0 constat** ; manuelle partielle ; aucune conformité revendiquée [T] |
| Performance | **partielle** : temps tenus, mémoire non tenue (UX-101) [M] |
| Sécurité | **inchangée et vérifiée** (M02 non abaissé) [T] |
| Préparation à la clôture M06 | **conditionnelle** (UX-101, V-UX-01, V-A11Y-02, V-NR-02) |
| Préparation à une exposition publique | **non** (SEC-06, SEC-07 ouverts ; aucun déploiement) |
