# Rapport M06-L11 — finition ciblée, audit final et préparation à l'intégration

Date : 02/01/2027. Branche `feature/m06-l10` (PR brouillon #35 vers `feature/module-06-ux-ui`, elle-même PR brouillon
#32 vers `main`). Autorisation : validation conditionnelle de L10-BIS au commit `652ab79` et mission L11 du
propriétaire. Étiquettes : [T] testé (commande exécutée), [O] observé (captures examinées), [M] mesuré,
[D] documenté seulement, [NV] non vérifié. Aucune fusion dans `main`, aucun déploiement, aucun arrêt ni aucune
migration de l'installation du propriétaire, module 07 non commencé.

## 1. SHA

| Rôle | SHA |
|---|---|
| Initial (validé L10-BIS) | `652ab79` |
| Applicatif final (dernier commit touchant `src/`) | **`45c9356`** |
| Documentaire final | commit de ce rapport (voir PR #35) |

Commits L11 : `d17bd4d` UX-129, `126b8b3` UX-130, `c0276bd` UX-131, `8cec70e` UX-132, `215d078` UX-116,
`8a49661` UX-117 + isolation + cas de relevé + note UX-59, `4f6b3d8` sessions, `1d5094c` graine 60605, `0b6e0a2`
UX-133 + scénario chiffré, `92d9ffa` audit de sécurité et procédure, `8e1bdcb` UX-134 + matrice, `1e26e41` UX-135,
`329a738` guides, risques, décisions, transmission, `6c75320` UX-136, `8d9d308` UX-137, `7888ae2` UX-138 / UX-139,
`45c9356` UX-138 (44 px). Diff `652ab79..45c9356` : 45 fichiers, +2 206 / −46.

## 2. CI et PR

| SHA | Run | Résultat |
|---|---|---|
| `1e26e41` | 53235404590 | échec : lint E999 (f-string 3.11) et `ui-a11y` 48/49 (UX-136) |
| `6c75320` | 53238377249 | 6/6 |
| `8d9d308` | 53240845298 | 6/6 |
| `7888ae2` | 53244300163 | échec : `ui-a11y` 48/49, cible mobile (UX-138, premier essai) |
| **`45c9356`** | **53247373119** | **6/6** (test Linux 3.11, windows-training, windows-qa-script, import worker 3.11 et 3.14, ui-a11y) |

La CI ne se déclenche pas sur une PR vers une branche de fonctionnalité : lancée par `gh workflow run ci.yml --ref
feature/m06-l10`. État de la fusion de #35 et CI de #32 : §18.

## 3. Skills

Utilisés : **systematic-debugging** (chaque échec de recette, d'audit et de CI : cause établie avant correction ;
UX-136 à UX-139, administrateur ajouté par la recette d'isolation, préparation M05 en file persistante) ;
**test-driven-development** (UX-133 : `test_m06_l11_revenue_unpriced.py` écrit et vu en échec avant la correction) ;
**frontend-design** et **dataviz** (graphique de projection UX-131 : zones non répétées, un seul axe, libellés en
encre de texte — recommandation retenue, appliquée à UX-134 ; la palette existante est conservée, aucune nouvelle
direction esthétique).
Non chargés : web-design-guidelines, fastapi-expert, api-and-interface-design, security-and-hardening,
python-performance-optimization, devops-engineer, github-actions-templates : l'audit de sécurité, la procédure et la
CI suivent les règles M02 et CI déjà en place, sans changement d'API ni de workflow. Skills ML non utilisés ; aucun
entraînement expérimental, modèle, réglage ni campagne.

## 4. Corrections esthétiques (§2)

| Défaut | Correction | Preuve |
|---|---|---|
| UX-130 | Fiches de stock et de prévision : libellé commercial, code exact, magasin nommé, jamais inventé | recettes L05, L07, captures 08, 12 [T][O] |
| UX-131 | Graphique de projection : zones non répétées, « 1re rupture », jours fermés | captures 14, 16 [O] |
| UX-132 | Filtres mobiles repliés et comptés (Prévisions, Produits à suivre) | captures 07, 11 à 320 px [O] |
| UX-116 | Filtres secondaires de la file groupés en grille | capture 11, 17 [O] |
| UX-134 | « 1re rupture » en encre de texte (contraste 4,37:1 → conforme) | audit 49/49 [T] |
| UX-136 | Bouton « Fermer » jamais comprimé par un titre long | CI `ui-a11y` [T] |
| UX-138 | Fiche de l'onglet Produits à 320 px : boutons à la ligne, commandes principales 44 px | page 347 → 320 px, audit 49/49 [T][M] |

## 5. Recommandations périmées (UX-129)

Une proposition d'un jeu **périmé** ou **historique** n'est jamais lue comme actuelle : quantité barrée avec sa note
dans la file (tableau et blocs mobiles), bandeau « Proposition périmée : elle ne peut plus servir de décision
aujourd'hui » avec les changements depuis le calcul et « Recalculer depuis la situation des stocks », indicateur
« Quantité (calcul non utilisable) », export marqué. UX-137 : sans proposition, l'indicateur s'intitule « Quantité »
et vaut « aucune proposée ». Preuves : `test_m06_l11_stale_surfaces.py`, tests JS (137/137), recette L05 77/77,
captures 13 et 14 (espace `recette-l10-supermarche-3`, réglages modifiés) [T][O].

## 6. Démonstration avec prix (§3)

Espace `reseau-alimentaire-prix-demonstration` (graine de recette **60605**, réservée avant usage) : ventes, prix et
stocks synthétiques importés par les **vraies chaînes d'import** (`scenario_commercial_prix_m06.py`). Contrôle
indépendant du CA (`controle_ca_m06_l11.py`, recalcul depuis les fichiers) : **27/27** ; juin 2025 = 35 368,94 €,
page 35 369 €. Aucun CA fictif : une vente sans prix n'est jamais comptée 0 (UX-133 : groupe sans vente valorisée =
« non disponible », UX-135 : aucun badge « partiel » sans valeur). Aucune marge. Scénario dirigeant en 7 étapes
(captures examinées) : CA prévu « non calculable : prix inconnu pour 21 jours-séries (montant partiel connu : 8 789 €) » ;
juillet 36 707 € partiel contre juin 35 369 € (+3,8 %) ; plus forte baisse Champagnes −688 € (−31,5 %), Tomates non
disponible ; produit CHAMPAGNE-75 ; prévisions Champagnes 344 € ; 24 références, 0 A ; méthode et définitions [T][O].

## 7. Recettes M05 (§6)

- Isolation A/B par rôle (`recette_m06_l11_isolation.py`) : **928/928** [T]. La commande `release`, ajoutée en L11,
  rétrograde ensuite l'administrateur créé : laissé actif, il faisait échouer B11 et C8 (recettes L09 qui exigent un
  seul administrateur) sur `8d9d308` ; après `release`, 18/18 et 11/11 [T].
- Relevés positif, nul, absent, périmé : `test_m06_l11_stock_cases.py` [T].
- Historiques `recette_m05_l09` 52/53 et `browser_recette_m05_l09` 42/43 : archivés **inchangés** (assertions non
  modifiées ; écarts expliqués dans `RAPPORT_L10_BIS.md` §12).
- Rejeu M05-L10 avec la graine 60601 : HTTP **46/46**, navigateur **86/86** [T]. Un premier lancement s'est arrêté à
  la préparation, avant tout contrôle : la recette entraîne dans son propre processus et héritait du mode de file
  persistant du serveur QA ; relancée dans un dossier neuf avec `HORIZON_PERSISTENT_QUEUE=0` pour la recette seule
  (le serveur garde sa file). 60602 non utilisée.

## 8. Mémoire et sessions (UX-101, §4)

Révocation côté serveur, ancien formulaire, cache arrière / avant réellement restauré puis purgé : 11/11 ;
`recette_m06_l03_session` 16/16 ; `recette_m06_l03_ux28` 8/8 sur `7888ae2` [T]. Aucune donnée protégée redevenue
accessible. Le cache arrière / avant n'est pas désactivé. Tas JS : V-PERF-01c **non tenu** (+61,7 % / +70,8 %, L10-BIS),
seuil inchangé : UX-101 **accepté sous réserve, non bloquant**. Sur `8d9d308`, `l03_ux28` a donné 7/8 (l'entraînement
synthétique s'est terminé avant la fin du premier tour de mesure : précondition de temps, non un défaut) ; 8/8 au
rejeu suivant, assertion inchangée.

## 9. Performances

V-PERF-01a : pire p95 **161 ms** (seuil 400) ; V-PERF-01b : **81,9 Kio** (seuil 150 Ko, graphiques à part 327,2 Kio),
mesurés sur `1e26e41` [M] ; delta jusqu'à `45c9356` : règles CSS et deux libellés, non remesuré [NV]. UX-92 tenu,
UX-59 reporté à M03 (`NOTE_OPTIMISATION_M03_UX59.md`, aucun gain annoncé). `BILAN_PERFORMANCES_MODULE_06.md`.

## 10. Sécurité et isolation

`AUDIT_SECURITE_ET_COMPATIBILITE.md` : protections M02 inchangées (CSP, CSRF, limites, quotas, worker borné), routes
ajoutées depuis `e77fe93` inventoriées, exports et journaux sans secret, isolation 928/928, sécurité 101 tests
réussis. `vercel.json` inchangé. **SEC-06 et SEC-07 ouverts.** Aucune exposition publique.

## 11. Migration et retour arrière

`PROCEDURE_INTEGRATION_ET_RESTAURATION.md` : migration d'identité v1 → v2 au démarrage (toute commande qui ouvre la
base avec le nouveau code la migre), sauvegarde à froid `cold_backup.py backup/verify/restore/compare`, fusion
`gh pr merge 32 --merge --match-head-commit`, retour arrière par `revert -m 1` et restauration. Répétition synthétique
(`repetition_integration_m06.py`, 1 124 comptes v1) : sauvegarde 0,89 s, migration 0,20 s idempotente, restauration
identique (291 fichiers), ancienne version refusée face à la v2 [T].

## 12. Parité M03 / M04 / M05

Aucun fichier de `src/forecasting`, `models`, `features`, `evaluation`, `data`, `inference` ni `pipeline.py` modifié
depuis `e77fe93` [T]. Sur `45c9356` (`PYTHONDONTWRITEBYTECODE=1`, `pytest -o addopts="" -q -rs`) :

| Ensemble | Résultat |
|---|---|
| `tests/module03` | 1 005 réussis (445 s) |
| `tests/module04` | 551 réussis |
| `tests/module05` | 1er passage : 531 réussis, 2 échecs (`test_m05_l11_bis_runner.py`, sous-processus sous charge) ; ces deux seuls : réussis ; fichier 17/17 ; 2e passage : **533 réussis**. Intermittents, fichiers inchangés depuis `e77fe93` |
| Tests M06 (unitaires et intégration) | 258 réussis |
| Tests JS (`node --test`) | 137/137 |
| Recettes M03 | HTTP 144/144, navigateur 60/60 |
| Recettes M04 | HTTP 81/81, navigateur 35/35 |
| Recettes M05 | HTTP 46/46, navigateur 86/86 |
| Recette globale M06 (19 recettes, `7888ae2`) | **474/474** |

Recette globale sur `8d9d308` : 4 écarts, tous analysés — B11, C8 (administrateur ajouté par la recette
d'isolation), R09 (UX-139, régression de L10-BIS : « référentiel produits »), `l03_ux28` (précondition de temps).
Aucune assertion relâchée. Verdicts **conservés** : M04 L11 NO GO ; M05 transfert non démontré ; aucune recommandation
globale, validation commerciale ni ordre automatique.

## 13. Accessibilité

Audit automatique complet sur `45c9356` : **49/49, 0 constat, 648 configurations**, contrôles négatifs **13/13** [T].
Constats trouvés en L11 et corrigés : contraste UX-134, cible « Fermer » UX-136, débordement UX-138, cible mobile
UX-138. Aucun lecteur d'écran réel ; un seul moteur ; aucune revendication WCAG.

## 14. Matrice des défauts

`MATRICE_CLOTURE_UX.md` (générée depuis le registre) : UX-01 à UX-139 ; **135 résolus**, 1 partiellement résolu
(UX-26, PASSWORD-RESET M02), 2 acceptés sous réserve (UX-101, UX-117), 1 reporté (UX-59), 0 non vérifié, 0 ouvert.
Aucun P0 ; aucun P1 ouvert.

## 15. Galerie

`docs/module_06/revue_l11/index.html` sur **`45c9356`** : 25 vues, **148 captures** (vues principales aux six tailles
320, 390, 768, 1366×768, 1366×900, 1920×1080 ; les autres en 1366×900 et 390), clair et sombre, 0 erreur JS ; trois
parcours sans son (pilotage, approvisionnement, import) ; 8,7 Mo. Échantillon examiné (Synthèse chiffrée, file à 320 px
sombre, fiche périmée, analyses en CA à 320 px) [O]. Aucun secret, compte réel, chemin personnel ni base SQLite
(recherche sur le HTML et le JSON). Archive autonome avec `LISEZ-MOI.txt` : `%LOCALAPPDATA%\Horizon-QA\…\revue_l11.zip`
(8,2 Mo, hors dépôt). Anciennes galeries conservées. Limite : libellés suffixés « (l11d) » issus des recettes.

## 16. Critères

Atteints : aucun P0 ni P1 ouvert ; V-NR, V-ROLE, V-ISO, V-SEC, V-DATA verts ; V-A11Y-01, V-RESP-01 verts ;
V-PERF-01a et b tenus. Non atteints : V-PERF-01c (UX-101) ; V-A11Y-02 partiel (lecteur d'écran) ; V-UX-01 non réalisée ;
V-VIS-01 non validé par le propriétaire. Détail : `MATRICE_VALIDATION_MODULE_06.md`.

## 17. Risques

`REGISTRE_RISQUES.md` (R-M06-1 à 10) ; principaux : anciennes invitations après migration v2, tas JS (UX-101),
première ouverture des analyses à 10 000 références (UX-59), moteur unique, absence de test utilisateur, SEC-06/07,
réserves scientifiques M04/M05 lues comme des garanties.

## 18. Conditions d'intégration dans `main`

Les six conditions de `PROCEDURE_INTEGRATION_ET_RESTAURATION.md` §1, dont la **décision écrite et datée du
propriétaire**. La fusion de #35 dans `feature/module-06-ux-ui` et la CI de #32 sont consignées dans la description
de #32 ; aucune fusion dans `main` n'est faite par ce lot.

## 19. Indisponibilité

Estimée à **10 à 20 minutes** pour 1 à 10 Go (arrêt, sauvegarde et vérification au débit observé ≈ 19 Mo/s,
mise à jour, migration < 1 s, démarrage et contrôles), taille réelle non mesurée ; retour arrière : ajouter la
restauration et la CI du revert.

## 20. Verdicts proposés

| Domaine | Verdict |
|---|---|
| Fonctionnel | **GO en développement local** (recettes, suites et CI vertes sur données synthétiques) |
| Esthétique | **GO conditionnel** : direction validée par le propriétaire ; galerie L11 à sa revue (facultative) |
| Expérience utilisateur réelle | **non évaluée** (aucun participant réel) |
| Accessibilité | **automatique conforme** ; lecteur d'écran et autres moteurs non vérifiés |
| Performances | **conditionnel** : a et b tenus ; c non tenu (UX-101, non bloquant) ; gros volumes UX-59 reportés |
| Sécurité | **conforme en local** (M02 intact, isolation 928/928) ; SEC-06 / SEC-07 ouverts |
| Développement local | **GO** |
| Préparation à l'intégration | **prête sous conditions** (§18) ; décision au propriétaire |
| Exposition publique | **NO GO** |

La décision finale d'intégration reste au propriétaire.
