# Module 04 — Rapport du lot L11 : validation scientifique finale

| | |
|---|---|
| Départ | `25650be` (L10 validé, CI 6/6) |
| Commits | `e2f1492` (arbitrages a à i appliqués au runner, D-M04-79) ; `e898445` (test indépendant d'un clone superficiel) = **SHA exécuté** ; commit de ce rapport |
| Autorisation | message du propriétaire « Mission M04-L11 — Validation scientifique finale d'Horizon », 25/12/2026 |
| Ouverture | sceau `benchmark/l11_ouverture.json`, écrit le 25/12/2026 à 22:20:28, avant toute génération ; **une seule campagne** |
| Résultat brut | `benchmark/l11_validation_finale.json` (JSON strict, `allow_nan=False`) ; journal : log QA 277 |
| Données | synthétiques uniquement : graines finales scellées (5) × entreprises « long » et « court » ; aucune donnée réelle ni externe |
| Recette graphique manuelle | **non réalisée** (facultative ; aucune interface modifiée en L11) |

## 1. Verdicts

| Verdict | Décision | Motif |
|---|---|---|
| 1. Validation scientifique du moteur | **NO GO** | 7 critères gelés sur 9 satisfaits ; **C2** (entreprise « long », profil `saison_tendance`) et **C5** (entreprise « court », intervalles en abstention) non satisfaits. Les neuf critères sont requis (`PLAN_VALIDATION.md` §4) ; aucun seuil n'est assoupli, aucune seconde tentative. |
| 2. Intégration dans `main` pour le développement local | **Favorable sous conditions, décision du propriétaire** (rien n'est fusionné) | Voir §8 : M04 ne régresse pas face à L00 (C1 satisfait sur les deux entreprises, sans abstention supplémentaire), ses défauts connus sont publiés à l'utilisateur, CI verte ; mais l'intégration ne vaut **pas** validation scientifique et doit garder les deux échecs visibles. |
| 3. Exposition publique | **NO GO** | SEC-06 (charge réelle, streaming de bout en bout) et SEC-07 (proxy HTTPS, domaine) restent ouverts ; indépendamment, le moteur n'est pas validé (verdict 1). |

## 2. Préparation (L11 §1-§2)

Les arbitrages a à i du propriétaire sont consignés **avant l'ouverture** dans `PROTOCOLE_L11.md` §4 et D-M04-79,
commités (`e2f1492`) et poussés. Le runner les applique ; ils sont testés sur des résultats fabriqués à la main
(`tests/module04/test_m04_l10_runner.py`, 33 tests, dont `test_arbitration_*`) :

- **b** : couverture publiée à part ; abstention supplémentaire de M04 sur une ligne prévue par L00 → C1, et C2
  pour le profil concerné, non satisfaits ; jamais zéro ni pénalité (`test_arbitration_b_*`,
  `test_coverage_vs_l00_counts_only_rows_predicted_by_l00`) ;
- **c** : repli C2 seulement si la baseline retenue sur la validation est la meilleure du profil, à chaque graine
  (`test_arbitration_c_*`) ;
- **e, f, g, i** : écarts individuels publiés ; RSS de l'arbre de processus (`TreeSampler`, test enfant +
  petit-enfant) ; horizon « évalué » sans chiffres refusé ; preuve CI sur le SHA exact ;
- référence L00 vérifiée (commit complet `3b1f1b74a3eb…` et empreinte `1d5008be…` de l'archive) ;
- résultat partiel atomique après chaque graine (`partiel.json`), analyse impossible publiée « non mesurée ».

Contrôles avant ouverture : `tests/module04` **394 réussis** sur `e2f1492` (log 276) ; essai technique sur les
données de **développement**, entreprise « court » seule (log 275) ; CI **6/6 verte** sur `e898445`
(run 51848245003 : test Linux 3.11, windows-import-worker 3.11 et 3.14, windows-qa-script, windows-training,
GitGuardian). Un premier run CI sur `e2f1492` a échoué sur un seul test nouveau (clone superficiel sans
`3b1f1b7`) ; corrigé dans le test seulement, aucun changement du runner. Arbre propre, aucun sceau, 3,56 Gio libres.

## 3. Exécution

```powershell
$env:HORIZON_M04_L11_AUTORISE = "1"
& $PY -X utf8 tests/validation/runner_m04_l11.py --jeu final `
    --autorisation "Mission M04-L11 — Validation scientifique finale d'Horizon (message du propriétaire, 25/12/2026)" `
    --work "$env:TEMP\horizon-qa-l11" --out docs/module_04/benchmark/l11_validation_finale.json `
    --ci-evidence "e89844524267d74d395b76ac4ca16939958da18a:51848245003:success"
```

SHA exécuté `e898445`, arbre propre (`dirty: false`), Python 3.14 natif. Durée **1 955,5 s** (32,6 min), un
sous-processus lourd à la fois. **30 sous-processus sur 30 réussis** (5 graines × 2 entreprises × M04 graine 42,
M04 graine 7, L00) ; 10 analyses sur 10 « mesurées » ; aucune interruption, aucun rejeu.

## 4. Les neuf critères

| # | Critère gelé | long | court | Verdict |
|---|---|---|---|---|
| 1 | weekly_WAPE h1-7 ≤ L00 et ≤ weekday_mean | 0,0925 ≤ 0,0948 et 0,0974 ; 0 abstention supplémentaire | 0,0998 ≤ 0,1088 et 0,1138 ; 0 abstention supplémentaire | **satisfait** |
| 2 | chaque profil ≤ 1,05 × meilleure baseline (ou repli documenté) | 8 profils sur 9 ; **`saison_tendance` 0,0832 / 0,0790 = 1,053** ; `toujours_nul` inapplicable | 4 profils sur 4 | **non satisfait** |
| 3 | \|biais\| ≤ 5 % global, ≤ 15 % par profil | −0,94 % ; profils ≤ 6,5 % | +1,15 % ; profils ≤ 7,0 % | **satisfait** |
| 4 | chaque horizon offert mesuré ou « non évalué » motivé | 7, 14, 28 évalués ; 90 non évalué (1 origine à fenêtre complète, minimum 3) | 7, 14 évalués ; 28 et 90 non évalués (motif) | **satisfait** |
| 5 | couverture 80 % ∈ [75, 85], 95 % central ≥ 90 %, pinball M04 ≤ L00 | 84,6 % ; 97,0 % ; 0,886 ≤ 0,903 (18 131 lignes) | **abstention** sur tous les niveaux (1 origine d'étalonnage, minimum 2) | **non satisfait** |
| 6 | écart de graines ≤ 5 % | 0,10 % (graines : 0,02 % à 0,96 %) | 0,20 % (0 % à 0,50 %) | **satisfait** (max 0,20 %) |
| 7 | temps long ≤ 2 × 254,3 s ; RSS ≤ 1 024 Mio | 135,5 s ≤ 508,6 s ; 362,2 Mio | 16,9 s ; 243,6 Mio | **satisfait** |
| 8 | scénario `sans_plan` | 10 runs | 10 runs | **satisfait** |
| 9 | CI Linux + Windows et sécurité M02 sur le SHA exact | run 51848245003, `e898445`, success | | **satisfait** |

### 4.1 C2 — profil `saison_tendance` (« long »)

| Graine finale | M04 | weekday_mean | seasonal_naive | L00 |
|---|---|---|---|---|
| 1 | 0,0803 | 0,0719 | 0,0770 | 0,0789 |
| 2 | 0,0794 | 0,0785 | 0,0828 | 0,0817 |
| 3 | 0,0969 | 0,0785 | 0,0810 | 0,0950 |
| 4 | 0,0836 | 0,0892 | 0,0925 | 0,0909 |
| 5 | 0,0758 | 0,0771 | 0,0969 | 0,0772 |
| **moyenne** | **0,0832** | **0,0790** | 0,0861 | 0,0847 |

Ratio 1,053 pour une tolérance gelée de 1,05 : l'écart est faible (0,3 point de tolérance), mais il est réel et le
critère est échoué. Aucun repli n'est applicable : M04 n'a retenu aucune baseline (LightGBM ou ensemble à chaque
graine « long »). La graine 3 porte l'essentiel de l'écart (M04 0,0969 contre 0,0785) ; aucune graine n'est
écartée (arbitrage a). M04 reste meilleur que L00 sur ce profil (0,0832 contre 0,0847).

### 4.2 C5 — intervalles de l'entreprise « court »

Sur 160 jours d'historique, le bloc d'étalonnage ne contient **qu'une origine** (112 lignes) ; la méthode L09
exige au moins 2 origines (les jours d'une même origine ne sont pas indépendants) et s'abstient donc sur tous les
niveaux. L'abstention est le comportement voulu (aucune fourchette inventée) ; selon §4.2, elle rend le critère non
satisfait. La pinball de L00 n'est pas comparée faute de quantiles M04. Ce constat était annoncé par L09 et L10
sur les données de développement ; il est confirmé sur le jeu final.

Pour « long », la sur-couverture constatée sur le développement en L10 (80 % = 86,3 %) **ne se reproduit pas** sur
le jeu final (84,6 %, dans la bande) ; elle reste proche de la borne haute.

## 5. Comparaison L00 → M04 (population commune, h 1-7, moyenne des 5 graines)

| Moteur | long weekly_WAPE | long biais | court weekly_WAPE | court biais |
|---|---|---|---|---|
| **M04** | **0,0925** | −0,94 % | **0,0998** | +1,15 % |
| L00 (`3b1f1b7`) | 0,0948 | −0,81 % | 0,1088 | +1,70 % |
| weekday_mean | 0,0974 | −0,94 % | 0,1138 | −3,08 % |
| seasonal_naive | 0,1182 | −0,38 % | 0,1307 | −1,15 % |
| naive | 0,2285 | −5,59 % | 0,2703 | −5,22 % |

Gain relatif de M04 sur L00 : −2,4 % d'erreur (« long »), −8,3 % (« court »). M04 bat L00 sur 4 graines « long »
sur 5 mais sur **2 graines « court » sur 5** (graines 1, 3 et 4 : L00 meilleur) : le gain moyen est modeste
et très inégal selon la graine sur historique court. Population commune :
3 621 à 3 638 lignes par graine (« long »), 448 (« court ») ; couverture 100 % de chaque moteur, aucune abstention.

**Modèles retenus par la sélection (validation)** — M04 « long » : LightGBM (graines 1-3), ensemble (4-5) ;
« court » : ensemble (1), ETS (2, 4, 5), LightGBM (3). L00 : LightGBM partout (marge de référence de 25 % ; ML-12).

## 6. Performance par profil et par horizon

**Profils** (weekly_WAPE M04 / meilleure baseline, moyenne des graines) — « long » : aberrations 0,177 / 0,191 ;
faible_volume 0,412 / 0,439 ; intermittent 0,613 / 0,649 ; nouveau_produit 0,105 / 0,112 ; promotions 0,132 /
0,144 ; rupture_regime 0,080 / 0,080 ; ruptures_stock 0,083 / 0,089 ; saison_tendance **0,083 / 0,079** ; stable
0,051 / 0,057 ; toujours_nul : inapplicable (part de prévisions positives : 100 % à chaque graine). « court » :
faible_volume 0,451 / 0,487 ; intermittent 0,601 / 0,686 ; promotions 0,112 / 0,122 ; saison_tendance 0,066 /
0,079. La meilleure baseline est `weekday_mean` pour chaque profil.

**Horizons** (qualification publiée dans chaque run, **validation**, modèle appris sur le train, WAPE jour, moyenne
des graines ; le test n'est mesuré que pour h 1-7) — « long » : J1-7 0,220 (13 origines) ; J8-14 0,223 (12) ;
J15-28 0,227 (10) ; 90 jours non évalué. « court » : J1-7 0,271 (4 origines) ; J8-14 0,272 (3) ; 28 et 90 jours
non évalués. Ces WAPE jour ne sont pas comparables aux weekly_WAPE du §5 (agrégation hebdomadaire).

## 7. Limites (sans ambiguïté)

- **Généralisation aux données réelles non démontrée.** Le jeu final est synthétique (`m04_synth`) : même un GO
  n'aurait pas prouvé la qualité sur des entreprises réelles.
- **Historiques courts** : intervalles en abstention (C5), horizons 28 et 90 jours non évalués, sélection instable
  entre modèles (ETS, ensemble, LightGBM selon la graine).
- **Ventes intermittentes et faibles volumes** : erreurs élevées (0,45 à 0,61) même si M04 bat les baselines ;
  biais positif jusqu'à +7,0 % (faible_volume « court »), dans la tolérance de 15 %.
- **Biais** : globalement faible ; `saison_tendance` « long » à −5,7 % (tolérance profil 15 %).
- **Toujours nul** : M04 prévoit une quantité positive pour 100 % des lignes de ce profil (inapplicable au critère,
  publié comme constat).
- **Étalonnage de l'incertitude** : empirique, sans garantie théorique après ré-entraînement (D-M04-72) ; 80 %
  « long » proche de la borne haute.
- **Écart de protocole L09** (D-M04-73) : les tranches d'étalonnage ont été changées après lecture du test-dev ;
  le jeu final n'avait jamais été vu, mais la méthode candidate n'est pas indépendante du développement.
- **Ressources** : mesurées sur une seule machine (Windows 11, Python 3.14) ; temps de L00 rejoué 55-57 s
  (« long »), contre 254,3 s pour la référence gelée de `reference_l00.json` (mesurée en L00 avec un autre
  protocole). Le seuil gelé est appliqué tel quel ; M04 prend 135,5 s, soit 2,4 × le L00 rejoué (185 s quand l'ensemble est
  retenu, graines 4-5) : la
  comparabilité est publiée, sans requalifier le critère.

## 8. Intégration dans `main` (verdict 2, motivé)

Arguments pour : non-régression mesurée face à L00 (C1, sans abstention supplémentaire), stabilité, ressources,
scénario sans plan, horizons motivés ; défauts ML-01 à ML-44 résolus ; CI verte ; sécurité M02 inchangée ;
l'interface publie déjà l'abstention des fourchettes (« non étalonnée ») et les horizons non évalués. Arguments
contre : moteur **non validé** ; deux défauts ouverts (ML-45, ML-46). Recommandation : intégration possible pour le
**développement local** sur demande explicite du propriétaire, avec sauvegarde préalable (procédure M03), en
gardant ML-45 et ML-46 ouverts et le verdict scientifique NO GO publié. Rien n'est fusionné en L11.

## 9. Plan de correction priorisé (proposé, **non exécuté**)

1. **ML-45 (P1, C5 court)** : étalonnage sur historique court. Pistes à évaluer sur le **développement**
   seulement : origines d'étalonnage glissantes plus courtes dans la validation, étalonnage mutualisé entre
   entreprises comparables, ou maintien assumé de l'abstention avec une règle de validation explicite pour les
   historiques courts (décision du propriétaire, pas un assouplissement rétroactif).
2. **ML-46 (P2, C2 saison_tendance)** : séries à saisonnalité et tendance. Pistes : caractéristiques saisonnières
   longues, pondération de l'ensemble, routage par profil (`selection.learn_routing`, outil expérimental D-M04-60)
   qualifié sur le développement.
3. Toute correction exige un **nouveau jeu final** (nouvelles graines scellées, décision datée) : le jeu
   91001-91005 est consommé et ne sera jamais rejoué (D-M04-24, D-M04-80).

## 10. Ressources

Campagne 1 955,5 s ; RSS de l'arbre (2 processus : lanceur du venv + interpréteur ; aucun processus ETS parallèle) :
M04 « long » 358,7 à 362,2 Mio, « court » 241,3 à 243,6 Mio ; L00 325,5 / 206,5 Mio. Mémoire libre ≥ 2 Gio
vérifiée avant chaque sous-processus. Aucun Docker, aucun nouveau venv, aucune dépendance nouvelle. Dossier de
travail QA supprimé après archivage ; aucun processus laissé actif.

## 11. Réserves

- Moteur **non validé** (C2, C5) ; ML-45 et ML-46 ouverts.
- SEC-06, SEC-07 ouverts ; ING-16, ING-24 partiels ; GAIN-NA et PASSWORD-RESET hérités.
- Recette graphique manuelle non réalisée (facultative).
- Module 05 non commencé.
