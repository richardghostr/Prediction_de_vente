# M05-L10 — Consolidation produit, performances et suivi des décisions de réapprovisionnement

Date : 28/12/2026. Branche `feature/module-05-inventory-optimization`, PR brouillon #31 (non fusionnée). Départ :
`7cfeba0` (L09 validé sous réserve). Code livré : `d76c6c5` → `df27545` ; recettes et mesures : `d51278b`.
L11 **non lancé** ; aucune graine finale ouverte ; aucune fusion, aucun déploiement.

## 1. En bref — six catégories

| Catégorie | Contenu |
|---|---|
| **Fonctionnalités opérationnelles** (testées, recette passée) | fraîcheur à trois états ; retrait de `stock_90` des parcours ; promotions annoncées (contrat 1.2) ; priorités du jour ; mode simple sans code interne ; journal des décisions, réponses, rapprochement explicite, chronologie réelle ; métriques et alertes `alertes-1` ; calcul en tâche de fond annulable ; archivage du journal (simulation par défaut) |
| **Résultats démontrés** (mesurés, reproductibles) | aucune valeur brute (NaN, objet) dans les vues, exports et API (tests + recette) ; optimisations sans changement de décision (empreinte fonctionnelle, §5) ; 100 références : 9,5 s, 284 Mio ; recette HTTP 46/46, navigateur 52/52 |
| **Expérimentaux** | propositions A du supermarché (qualification expérimentale, transfert observé en développement seulement, L09-A) |
| **Conditionnels** | B « promotion non prise en compte » et autres B : quantités indicatives sous hypothèses |
| **Non recommandables** | toute quantité pour réseau, fournisseur variable, pièces intermittentes, e-commerce et périssables (L08-B inchangé) ; tout effet chiffré de promotion ; toute lecture des mesures de suivi comme performance du moteur |
| **Risques ouverts** | `REGISTRE_RISQUES.md` : validation indépendante absente (R-L10-1), information du jour lue le lendemain (R-L10-2), performance et hétérogénéité à 1 000 références (R-L10-4/5), STK-14/15/18/21 |

## 2. L10-A — valeurs brutes, fraîcheur, `stock_90`

- **« NaN » (YAOURT), reproduit puis corrigé** : `step` et `admissible` étaient publiés comme objets et formatés comme
  nombres ; le délai lisait une clé inexistante. Schéma `/2` à plat (nombre fini ou `null` + motif lisible),
  formateur `num()` qui refuse objets et non-finis (D-M05-89). Tests `test_m05_l10_display.py`.
- **Fraîcheur** : `actuelle` / `historique` / `perimee`, dates des ventes, du relevé, de la décision et du calcul
  publiées séparément ; un jeu ancien n'est jamais une décision actuelle (`verify` 409 `consultation_historique`,
  export marqué « CONSULTATION HISTORIQUE »).
- **`stock_90`** : plus affiché en mode simple (fiche série, prévisions, fiabilité, suivi) ; en mode expert,
  « quantile 90 % des ventes sur 7 jours » avec périmètre et limites ; champ d'API conservé et documenté
  (`CONTRAT_API_INVENTAIRE.md` §7, D-M05-91). Tests anti-retour `test_m05_l10_stock90.py`.
- **Régression trouvée par la CI et corrigée (L10-11)** : le nouveau motif de surveillance avait retiré les mots
  « stock conseillé » dont dépendent deux tests M04/unitaires (`test_ml51_coverage_alert_still_raised_on_a_sufficient_count`,
  `test_status_rule`) ; CI rouge sur `38e0c31` (run 52196705061). Motif rétabli sous la forme « quantile nominal 90 %
  des ventes sur 7 jours (ancien libellé « stock conseillé ») », aucune assertion modifiée ; 520 tests liés au suivi
  et au module 05 réussis en local.

## 3. L10-B — promotions (P0-P9)

Table `promotion` (contrat 1.2). La prévision reste émise **sans plan** (scénario de l'étalonnage) : un plan
disponible n'est pas un modèle qui l'utilise. Une promotion active connue à `t` qui touche la période de protection
est publiée (période, date de connaissance, modèle, `plan_used` = faux, limite) et déclasse A en B
`promotion_non_prise_en_compte` ; aucun coefficient, aucune promotion déduite d'un pic, aucun effet causal ; plan
modifié = jeu périmé (D-M05-90). Recette L10-F : une promotion annoncée **le jour même** n'était pas lue et rien ne le
disait ; elle est maintenant publiée « annoncée après la date de décision, non lue par ce calcul » (D-M05-97). Tests :
`test_m05_l10_promotions.py` (13). Aucune comparaison scientifique nouvelle n'a été faite (aucun critère
pré-enregistré).

## 4. L10-C — expérience utilisateur

Priorités du jour (six règles fixes, un produit une fois, aucun score) ; fiche autour de quatre questions ; unités
accordées (1 pièce, 12 pièces, 2,5 kg), identifiants jamais convertis (« 007 ») ; graphique : relevés en points,
projection en tirets, repères étiquetés, tableau des données en alternative ; mode simple sans H_F0, lots, codes de
défauts, méthodes, chemins ni codes de motifs ; mode expert complet ; limites visibles dans les deux modes. Tests
`test_m05_l10_ux.py` (14).

Revue des captures (L09 et L10, inspectées une à une) : défauts trouvés et corrigés en L10-F — noms de tables et
classes de profil en mode simple (L10-5), mots courts coupés (L10-6), étiquettes du graphique sur l'axe à 320 px
(L10-7), formule « Non évalué — historique insuffisant. » absente (L10-8), bandeau comprimé à 320 px (L10-9). Reste
mineur : un bouton dépasse légèrement de sa carte à 320 px (L10-10, ouvert).

## 5. L10-D — performances

Banc `tests/performance/benchmark_inventory_l10.py` (graine 20261229, 600 jours, A, B et C réels, capacités
déclarées). Résultats : `benchmark/l10/performance.json`.

| Palier | Avant L10 | Après L10 | Niveaux | Objectif |
|---|---|---|---|---|
| 100 réf. | 20,7 s ; 274 Mio | **9,5 s ; 284 Mio** | A 65 / B 33 / C 2 (64 A exécutables) | — |
| 1 000 réf. | 198,7 s ; 2 020 Mio | **86,8 s ; 1 874 Mio** | A 0 / B 69 / C 931 | < 20 s et < 500 Mio : **non atteint** |
| 10 000 réf. | non mesuré | non mesuré (RAM libre ≈ 2,6 Gio) | — | — |

Étapes à 1 000 : reconstitution M04 43,1 s, chaîne de décision 24,1 s, données d'étalonnage 4,1 s, publication 4,0 s.
Optimisations : sélection glissante par recherche dichotomique et jointure limitée à h ≤ 7 (un seul candidat),
regroupements par série calculés une fois, contraintes et calendrier mémorisés.

**Équivalence** : à 100 références, mêmes niveaux, situations, quantités, motifs, unités, exécutabilité ; seules
diffèrent les empreintes de recommandation et 7 textes de motif (code « REEL-BIAIS » retiré du mode simple par
L10-C). Tests d'équivalence de `select` : `test_m05_l10_perf.py`.

À 1 000 références, 900 séries sont C `etalonnage_heterogene` : les volumes λ = 2 à 12 d'un même profil sont jugés
hétérogènes (le test gagne en puissance avec l'effectif). Aucun seuil abaissé : publié comme STK-22 / R-L10-4.

Tâche de fond (D-M05-95) : progression réelle par étapes, annulation avant toute écriture (observée en recette : 43 %,
aucun jeu publié, jeu précédent conservé), double clic = même tâche, verrou partagé, tâche orpheline interrompue,
permissions au lancement (lecteur 403).

## 6. L10-E — STK-11, journal et suivi

Contrat : `CONTRAT_SUIVI_DECISIONS.md`. Journal en ajout seul, chaîné, isolé par organisation et espace ; décisions
figées une fois ; calcul / publication / consultation / réponse / commande déclarée / réception distingués ; un
rafraîchissement ne crée aucune décision ; réponses et corrections tracées ; rapprochement explicite, jamais forcé ;
métriques avec population, période, effectif, dénominateur, exclusions, unité, provenance ; alertes `alertes-1`
figées avant mesure, aucune action automatique ; archivage simulé par défaut. Tests `test_m05_l10_journal.py` (19) :
ligne illisible, chaîne rompue, concurrence, disque plein, archive corrompue, archivage interrompu, restauration,
reprise de tâche, doublon, isolation, permissions.

Défaut trouvé par la recette : un recalcul du même jour effaçait du suivi la réponse et le rapprochement de la décision
précédente. Corrigé : la décision répondue prime (D-M05-99).

Volume annuel estimé (2,17 ko mesurés par décision, 7 décisions par semaine, 2 événements de 450 o) : ≈ 112 Mo pour
100 références, ≈ 1,12 Go pour 1 000, non compressé.

## 7. L10-F — recette de bout en bout

Serveur uvicorn isolé (port 8041, `WORKSPACES_DIR` QA possédé, `HORIZON_TODAY=2025-08-23`), graine 50599.

- **HTTP** (`tests/e2e/recette_m05_l10.py`) : **46/46**. Supermarché A positive ; suivie puis commande déclarée et
  rapprochée ; modifiée, refusée, reportée ; réception partielle ; retard ; stock insuffisant (rupture actuelle) ;
  promotion annoncée, du jour, ignorée par le modèle ; rupture pendant la promotion ; marge inconnue ; jeu périmé et
  réutilisation refusée ; correction antidatée sans effet sur la décision figée ; unités (2,5 kg) ; deux
  organisations ; lecteur ; sans historique ; Z1 ; périssables ; export ; annulation réelle ; M03 et M04 servis.
- **Navigateur** (`tests/e2e/browser_recette_m05_l10.mjs`, Edge headless) : **52/52**. Calcul en tâche de fond,
  priorités, produits, fiche (promotion, graphique et tableau, chronologie, réponse saisie), simulation, fournisseurs,
  préparation, suivi ; simple / expert ; clair / sombre ; 320, 390, 768, 1 366, 1 920 px sans débordement ; lecteur ;
  aucune exception JS.
- Captures **inspectées** (vue d'ensemble, produits, fiche, simulation, fournisseurs, préparation, suivi, chronologie,
  mobile, clair et sombre) : `benchmark/l10/recette/captures/` (identifiants masqués). Les défauts L10-3 à L10-9 ont
  été trouvés ainsi, corrigés, puis la recette entière a été rejouée sur un dossier neuf.
- Recette graphique **manuelle** : non réalisée (facultative).

## 8. §22 — `test_async_wait_does_not_hold_api_threads`

**Non traité** (secondaire) : aucune instabilité reproduite pendant L10 ; aucune attente bloquante démontrée ; aucun
seuil modifié.

## 9. Matrice de clôture des STK

| STK | Avant L10 | Correction L10 | Test / preuve | Risque restant | Suite |
|---|---|---|---|---|---|
| 01 | données opérationnelles importables (L09) | promotions (1.2), information du jour signalée | `test_m05_l10_promotions.py`, recette HTTP | R-L10-1, R-L10-2 | L11 |
| 02 | `stock_90` affiché (table commune) | retiré des parcours ; expert seulement | `test_m05_l10_stock90.py` | champ d'API conservé | — |
| 03 | Z1 : petit stock commun affiché | idem 02 ; Z1 = C dans Stocks | `test_m05_l10_stock90.py`, recette (Z1 jamais A) | — | — |
| 04 | couverture hors semaines censurées (existant) | inchangé | — | existant M04 | M04 |
| 05 | confiné | résolu (aucune promesse par produit) | `test_m05_l10_stock90.py`, navigateur | — | — |
| 06 | en partie traité | résolu (quantité seulement en A) | navigateur, export | — | — |
| 07 | en partie traité (L02) | inchangé | — | censure M04 | M04 |
| 08 | 7 jours affichés | expert seulement, « sur 7 jours » explicite | `test_m05_l10_stock90.py` | — | — |
| 09 | confiné | export marqué selon la fraîcheur | recette HTTP | « Compléter votre fichier » (M03) confiné | — |
| 10 | confiné | résolu (aucun conseil global) | `test_m05_l10_stock90.py` | — | — |
| 11 | ouvert | journal, suivi, alertes par produit | `test_m05_l10_journal.py`, recette | dérive par profil agrégé (R-L10-7) | après L11 |
| 12 | limite assumée | inchangé | — | — | — |
| 13, 16, 17, 19, 20 | résolus (L06-L08-A-BIS) | inchangés | — | — | — |
| 14, 15, 18, 21 | ouverts (L08-B) | non traités | — | R-L10-10 | propriétaire |
| 22 (nouveau) | — | constat publié | `performance.json` | R-L10-4 | à pré-enregistrer |
| 23 (nouveau) | — | 198,7 → 86,8 s à 1 000 | `performance.json` | R-L10-5 | optimisation M04 |

## 10. Graines

Consommée : 50599 (recette L10). Libre : 50586 (proposée pour la mise au point du runner L11). Fermées : 95001-95010,
91001-91005, 33201 ; 52001-52020 consommées, jamais rejouées. Graines de test : 20261227, 20261228, 20261229.

## 11. L11 préparé, non exécuté

`PROTOCOLE_L11.md` (proposé, **non gelé**) : critères repris de L08-B et L09-A sans changement de seuil, effectifs
proportionnés à 10 graines (à confirmer), populations moteur simplifié / chaîne réelle séparées, comparateurs,
refus, coût (≈ 2 h), vérifications préalables (dont un test de scellement M05 à écrire), ouverture unique sur
autorisation datée.

## 12. Commandes et résultats

```
PY=%LOCALAPPDATA%\Horizon\venv\Scripts\python.exe
$PY -X utf8 -m pytest -o addopts="" -q tests/module05                  # 426 réussis (df27545)
$PY -X utf8 -m pytest -o addopts="" -q <tests citant tracking> tests/module05   # 520 réussis (correctif L10-11)
$PY -m flake8 src tests --select=E9,F63,F7,F82                         # 0
$PY -X utf8 tests/performance/benchmark_inventory_l10.py --paliers 100,1000 --save docs/module_05/benchmark/l10/performance.json
$PY -X utf8 tests/e2e/recette_m05_l10.py 8041 <qa>/recette_http.json   # 46/46
node tests/e2e/browser_recette_m05_l10.mjs 8041 <creds> <qa>/preuves <qa>/recette_http.json   # 52/52
```

CI de la PR #31 : voir la description de la PR (résultat cité sur le SHA livré).
