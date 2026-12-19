# Rapport M03-L07 — Imports incrémentaux, idempotence, corrections et préservation des réglages

Lot réalisé le 18/12/2026 dans le worktree `module03-dev` (branche `feature/module-03-data-engineering`,
PR #19 en brouillon, non fusionnée). Données exclusivement synthétiques, répertoires QA isolés, serveur de
recette isolé sur le port 8017. Le checkout principal, les espaces réels et l'instance du port 8000 n'ont
pas été touchés. Aucun déploiement.

## 1. Résumé exécutif

Une entreprise peut désormais alimenter Horizon au fil des mois sans rien perdre :
- chaque dépôt est **comparé** à la version publiée (delta jour × série, résumé par mois et par magasin) ;
- un ajout de période est appliqué automatiquement ; une correction ou un remplacement n'est **jamais**
  appliqué sans décision explicite, montrée avant publication et confirmée ;
- un fichier déjà importé (même renommé, réordonné, ou en XLSX au lieu de CSV) ne crée aucune version ;
  un ancien fichier redéposé après une correction ne l'annule pas ;
- les réglages (exclusions, périodes non fiables, réglages de modèle et de sélection) sont conservés ;
  une configuration ou des réglages illisibles bloquent au lieu d'être remplacés par des défauts.

ING-06, dernier défaut connu du registre, est **résolu** : les 2 xfail stricts sont passés en XPASS
strict, puis leurs marqueurs ont été retirés. Le scénario H obligatoire passe entièrement par HTTP.
Les recettes HTTP (100/100) et Edge headless (59/59) passent. Le benchmark a révélé un défaut réel
(normalisation d'un dépôt incrémental, D63) ; il est corrigé et couvert par un test.

## 2. SHA initial et final

- Initial : `86735e1adc5be31fb8d7f080327d477c5be652d4` (fin de L06) ; `main` = `0606f28`.
- Dernier commit de code et de tests : `3146343f69d9ccd6298fc8b54a8cd0f0f305ec50`, CI verte (6/6).
- Final : le commit qui complète ce rapport (`docs(m03-l07): rapport L07 complété…`). C'est la tête de la
  PR #19. Il ne modifie que ce fichier ; son SHA et sa CI sont donnés dans la description de la PR.

## 3. Commits poussés

Poussés sans force sur `feature/module-03-data-engineering`, au-dessus de `86735e1` :

| SHA | Sous-lots | Contenu |
|---|---|---|
| `32742c5` | A–G | delta explicable, modes ajout/correction/remplacement, idempotence, ING-06 résolu, tests existants adaptés |
| `b5c67ca` | H | étape de décision dans l'assistant d'import, recettes HTTP et Edge des trois modes |
| `871e292` | validation | imports incrémentaux, scénario H par HTTP, entreprises BZ et suivantes, benchmark |
| `3146343` | documentation | rapport, `IMPORTS_INCREMENTAUX.md`, `IDEMPOTENCE_ET_CORRECTIONS.md`, D55–D63, plans, matrice |
| (tête) | documentation | ce rapport complété (§2, §3, §20, verdict) |

## 4. Résultats de l'audit initial (L07-A)

Les quatre constats ont été reproduits sur le code non modifié (script `repro_audit.py`, journal 120).
Des tests ont été écrits **avant** les corrections (`tests/module03/test_m03_l07_audit.py`, journal 121 :
5 échecs, tous liés aux constats) :

| Constat | Reproduction (avant) | Après |
|---|---|---|
| 1. `upgrade_config()` réécrit `models`/`selection` depuis les défauts | `relative_tolerance` 0,05 → 0,01 ; `weekday_mean.weeks` 6 → 4 | conservés ; second appel sans effet |
| 2. L'identité de version inclut les sources brutes | mêmes ventes réordonnées → 2 versions | 1 version (identité = contenu métier, D55) |
| 3. Erreur de lecture dans `settings_guard._previous()` = « aucun réglage » | `_previous` → `{}`, exclusions perdues | 409 `settings_unreadable`, pointeur inchangé |
| 4. Magasin unique → magasin unique pris pour une preuve | exclusion reportée sur (M9, A2) sans question | 409 `reimport_risk` avec correspondance **proposée** ; appliquée après confirmation |

Cartographie du flux : voir `IMPORTS_INCREMENTAUX.md` §1.

## 5. Corrections réalisées

- Identité de version par contenu métier (D55) ; blobs des versions lus par `versions.version_blobs`
  (identité L06 ou résumé L07), utilisé par la vérification et la rétention.
- Delta et modes (D56, D57) ; décision `series_unrelated` (aucune série commune sur une période recouverte :
  nouvelles références ou codes renommés ; un ajout aurait dédoublé l'historique sous deux clés).
- Plan d'import lié à l'état vu (D58).
- Configuration versionnée, migrations minimales, réglages personnalisés capturés (D59).
- Réglages stricts ; correspondances proposées puis confirmées (`identity_links`) ou mises en attente
  (`keep_absent_settings`) ; `problems[].from` structuré (D60).
- Séries absentes d'un ajout : jours inconnus (D61).
- Normalisation incrémentale (D63), trouvée par le benchmark : sans elle, les zéros écrits d'une série
  déjà vendue (début de mois, mois sans vente) devenaient « imputés »/« inconnus », et un réimport de
  l'historique complet n'était plus reconnu identique (palier 10 000 lignes).
- Activation (retour arrière) : contrôles et lectures sous le verrou de publication.
- Interface : étape de décision dans l'assistant existant (§7), bandeaux de résultat par mode.

## 6. Architecture du moteur de delta

`src/ingestion/delta.py` : lecture stricte de la table publiée (identifiants en texte, `keep_default_na`
désactivé), faits canoniques (identifiants exacts, 0 ≠ inconnu, prix observé seulement), jointure externe
sur (magasin, produit, jour) avec classes `added`/`identical`/`changed`/`parent_only`, résumé lisible
borné (`horizon.import-delta/1.0`), empreintes SHA-256 série × mois, portée de correction (`Scope`),
application (`append`/`correction`/`replace`) avec régularisation des jours et invariant « rien hors
portée ». Aucune comparaison par agrégat global. Détail et exemple : `IMPORTS_INCREMENTAUX.md` §2.

## 7. Fonctionnement des trois modes

- **Ajout** : automatique quand le dépôt n'apporte que du nouveau ; historique intact, réglages
  conservés, version liée à sa parente, anciens modèles disponibles (signalés « antérieurs »).
- **Correction** : aperçu avant publication (plage, magasins, mois avant/après, séries), choix explicite,
  case de confirmation, jeton du plan ; portée `series` ou `stores` ; un magasin absent du fichier n'est
  jamais touché ; dépôt hors portée refusé.
- **Remplacement** : jamais choisi en silence ; l'ancienne version reste restaurable.

Interface : aucun choix présélectionné, bouton inactif sans confirmation, vocabulaire sans jargon, aucun
identifiant technique ni empreinte (contrôlé par la recette Edge). Captures :
`recette-l07/edge2/preuves/17` à `21-l07-*.png`.

## 8. Preuves d'idempotence

Table complète : `IDEMPOTENCE_ET_CORRECTIONS.md` §2, chaque ligne liée à un test vert. Le réimport sans
effet laisse un événement d'audit borné (`reimport_unchanged` / `reimport_already_imported`) et ne
modifie ni la version active, ni la configuration, ni les réglages, ni les modèles ou rapports.

## 9. Résolution d'ING-06

- `integrity::test_c_custom_model_settings_survive_upgrade` : **XPASS strict** constaté (journal 123),
  marqueur retiré.
- `companies::test_c_company_h_second_deposit_appends` : **XPASS strict** constaté (journal 123),
  marqueur retiré.
- ING-06 déplacé dans `RESOLVED_DEFECTS`, matrice « RÉSOLU » ; registre actif vide. Le contrôle du
  mécanisme `known_defect` utilise désormais un défaut temporaire (`monkeypatch`).
- `409 reimport_risk` conservé partout où aucune correspondance n'est démontrée.

## 10. Préservation de la configuration

Séparation : `settings.yaml` 1.1 (exclusions, périodes non fiables, `model_settings`) et `pipeline.yaml`
généré (révision 3). Pays/calendrier et politique des jours absents sont repris de l'espace par défaut
(l'interface les pré-remplit) ; les changer impose un remplacement explicite (`policy_changed`).
Corruption : `test_corrupted_or_unknown_config_blocks_instead_of_defaults` (YAML illisible, document
invalide, révision inconnue → bloqué, fichier jamais réécrit).

Changement de comportement assumé : un ancien test (`test_phase1_flow`) fabriquait un « ancien »
`complexity_order` qui n'a jamais été une valeur par défaut. Selon ING-06, une telle valeur est un choix de
l'utilisateur, conservé. Le test utilise maintenant la vraie valeur par défaut historique (commit
`3c7ce55`), qui est bien mise à niveau.

## 11. Résultats détaillés de l'entreprise H

Par HTTP (`l07_api::test_company_h_scenario_over_http` et recette HTTP « L07 H1 » à « L07 H ») :

| Étape | Résultat |
|---|---|
| 1. Janvier–juin | `initial`, v1 |
| 2. Juillet–décembre | `append`, v2 ; séries-mois : 24 identiques, 24 nouvelles, 0 modifiée ; total = H1 + H2 |
| 3. Correction oct.–déc. | 409 `import_mode_required` (octobre 496 → 744 sur la recette), 422 `plan_required` sans confirmation, `plan_stale` pour un jeton forgé, 403 lecteur, 404 autre organisation, puis `correction` confirmée → v3 ; 12 séries-mois modifiées, 36 identiques |
| 4. Ancienne source renommée et réordonnée | `already_imported`, aucune version ; total final = H1 + H2 + correction |

3 versions, pas de quatrième ; empreintes mensuelles hors oct.–déc. identiques entre v2 et v3 ;
lignée v1 → v2 → v3 sans cycle ; retour arrière v3 → v2 → v3 exact ; manifeste de v2 inchangé.

## 12. Tests de concurrence

- Deux ajouts identiques simultanés sur un espace : un publié, l'autre « inchangé » (ou refusé
  `plan_stale` si une première vente a changé entre-temps) ; aucun doublon, 2 versions.
- Trois remplacements simultanés (L06) : sérialisés, tous publiés. Une première version du contrôle D63
  les refusait à tort (journal 134, 1 échec) ; le contrôle a été restreint aux premières ventes.
- Deux espaces en parallèle : deux ajouts publiés indépendamment (verrous par espace, aucun verrou global).
- Réglages modifiés entre l'aperçu et la confirmation : `plan_stale`.
- Entraînement en cours : import refusé (409), préparation possible (L06, recette HTTP).
- Tâche en file déjà épinglée à une version : refusée si la version change (L06, toujours vert).
- Jeton forgé ou d'une autre organisation : `plan_stale`.

## 13. Pannes et restauration

- Arrêt brutal pendant la publication d'un ajout (3 points d'arrêt) : état entier, avant ou après, jamais
  mélangé ; puis réimport sans doublon.
- Quota dépassé et disque plein pendant un ajout : rien publié (instantané identique hors dépôt en
  attente).
- Pannes L06 aux étapes 1 à 12, BN/BO, sauvegarde/restauration : toujours vertes (helpers L06 passés en
  remplacement explicite, la sémantique de ces tests).
- Retour arrière après plusieurs ajouts et corrections : scénario H, mensuel sur deux ans (19 versions
  linéaires).

## 14. Entreprises synthétiques

Entreprises A à BY rejouées par la suite complète (aucune régression ; les tests qui supposaient un
remplacement silencieux demandent désormais un remplacement explicite, avec justification en commentaire).
Nouvelles entreprises L07 (attendus calculés indépendamment) :

| Id | Cas | Test |
|---|---|---|
| BZ | imports mensuels sur 2 ans | `l07_incremental::test_monthly_imports_over_two_years_build_a_linear_lineage` |
| CA | correction au milieu d'un historique de 3 ans | `l07_companies::test_ca_correction_in_the_middle_of_a_three_year_history` |
| CB | correction d'un seul magasin | `l07_incremental::test_correction_of_one_store_changes_nothing_else` |
| CC | plusieurs magasins et deux devises (prix observés) | `l07_companies::test_cc_several_stores_with_prices_in_two_currencies_append_keeps_each_store` |
| CD | réimports renommés / réordonnés, CSV puis XLSX | `l07_incremental::test_same_file_twice_*`, `test_xlsx_and_csv_*` |
| CE | doublon technique vs transactions identiques légitimes | `l07_companies::test_ce_technical_duplicate_file_versus_identical_legitimate_tickets` |
| CF | série qui disparaît puis réapparaît | `l07_incremental::test_absent_series_in_an_append_is_unknown_never_zero_and_can_reappear` |
| CG | exclusions et réglages de modèle conservés | `l07_incremental::test_append_keeps_history_settings_and_links_to_its_parent` |
| CH | configuration corrompue | `l07_incremental::test_corrupted_or_unknown_config_blocks_instead_of_defaults` |
| CI | réimport d'une ancienne source déjà corrigée | `l07_incremental::test_company_h_scenario_*` |
| CJ | identifiants Unicode et zéros initiaux | `l07_incremental::test_unicode_identifiers_and_leading_zeros_stay_distinct_across_appends` |
| CK | concurrence et interruptions | `l07_incremental::test_two_appends_*`, `test_interrupted_append_*` |
| CL | zéros écrits d'une série déjà vendue dans un ajout (D63) | `l07_incremental::test_written_zeros_of_an_already_sold_series_stay_written_zeros_in_an_append` |

Limite : la devise n'est pas un concept du contrat ; CC vérifie seulement que les prix observés de chaque
magasin sont comparés séparément (un prix changé sur un magasin est une différence, jamais appliquée en
silence).

## 15. pytest avant / après

- Avant (86735e1) : 1184 réussis, 0 échec, 9 ignorés, 2 xfail stricts.
- Intermédiaire (journal 122, module 03 seul) : 54 échecs, triés : tests qui supposaient le remplacement
  silencieux (adaptés en remplacement explicite), `test_BG` (sémantique L07 : aucun manifeste d'import
  pour un réimport sans effet ; événement d'audit à la place), blobs lus depuis l'identité (corrigé :
  `version_blobs`), 2 XPASS stricts. Les `UnicodeDecodeError` du journal 122 étaient des avertissements de
  fils de lecture de sous-processus, pas des échecs.
- Journal 123 : 1189 réussis, 2 échecs. `test_phase1_flow` (§10) a été corrigé. Le test du fichier
  d'arrêt avait échoué par manque de temps, parce que des tests ciblés tournaient en même temps : relancé
  seul, il passe.
- Journal 134 : 1226 réussis, 1 échec (trois remplacements simultanés refusés à tort par la première
  version du contrôle D63, corrigé, §12).
- **Final (journal 135, code final) : 1227 réussis, 0 échec, 9 ignorés, 0 xfail, 0 XPASS.** Lint CI
  (`flake8 --select=E9,F63,F7,F82`) : 0. Nouveaux tests L07 : 5 cas (audit) + 30 cas (incrémental, 28 fonctions) + 3 (API) +
  3 (entreprises).

## 16. Évolution des xfail

2 → **0**. Aucun nouveau skip ni xfail. Les 9 tests ignorés sont ceux d'avant L07 (inchangés).

## 17. Recettes HTTP et navigateur

- Sur le code final (après D63) : HTTP **100/100** (journal 137, `recette-l07/http3`) et Edge **59/59**
  (journal 139, `recette-l07/edge3/preuves`), 0 exception JavaScript.
- HTTP (journal 127, serveur isolé 8017, comptes neufs) : **100/100**, dont 16 contrôles L07 (scénario H,
  entraînement après ajout, plan forgé, lecteur, autre organisation, aperçu sans chemin ni empreinte,
  fichier sans rapport → décision). Première passe (journal 125) : 96/99. Les 3 échecs venaient d'un
  parcours L04 qui déposait un fichier sans rapport dans un espace rempli : décision désormais prise
  explicitement.
- Edge headless (journal 131, preuves `recette-l07/edge2/preuves`) : **59/59**, dont 15 contrôles L07
  (ajout sans question, décision avant correction, avant/après d'octobre, aucun choix présélectionné,
  correction appliquée, déjà importé, codes sans rapport → ajout ou remplacement, remplacement
  confirmé), 0 exception JavaScript. Première passe (journal 129) : 58/59. Après la correction manuelle
  de la quantité, le dépôt était classé en ajout ; le contrôle accepte maintenant tout mode publié.
- Recette visuelle manuelle : facultative, non réalisée par l'utilisateur à ce jour.

## 18. Validation de l'entraînement

Sans refonte ML (M04) :
- entraînement après le premier import : lié à v1 ;
- après un ajout, l'ancien `run.json` est inchangé (octet pour octet) et le statut du modèle est
  `different` ; le réglage personnalisé (`relative_tolerance`, `complexity_order`) est conservé et appliqué
  au nouvel entraînement (candidats = ceux choisis) ;
- le nouvel entraînement est lié à v2 ;
- retour arrière : la provenance est respectée (modèle v2 signalé `different` sur v1) ;
- un modèle sans version n'en reçoit jamais (`unknown`) ;
- par HTTP : entraînement réel après ajout, lié à v2, puis modèle signalé « antérieur » après la
  correction.

## 19. Benchmarks et ressources

`tests/performance/benchmark_incremental.py --save` (journal 133, `results/incremental.json`). Un palier
par processus, garde-fou mémoire. Pic RSS = mémoire physique de crête du processus (pas tracemalloc).

| Lignes | Séries | Initial | Delta seul | Ajout | Correction | Réimport identique | Pic RSS | Version (gzip) | Besoin temporaire max |
|---|---|---|---|---|---|---|---|---|---|
| 1 095 | 3 | 0,25 s | 0,02 s | 0,29 s | 0,29 s | 0,11 s | 83 Mio | 0,02 Mio | 0,13 Mio |
| 9 855 | 27 | 0,57 s | 0,05 s | 0,72 s | 0,70 s | 0,30 s | 120 Mio | 0,10 Mio | 1,05 Mio |
| 100 010 | 274 | 3,55 s | 0,40 s | 4,98 s | 4,60 s | 2,52 s | 265 Mio | 0,89 Mio | 10,5 Mio |
| 500 050 | 1 370 | 17,8 s | 1,84 s | 24,5 s | 23,4 s | 14,4 s | 987 Mio | 4,39 Mio | 52,3 Mio |

Disque à 500k : 3 versions = 12,5 Mio ; bruts 12,0 Mio ; vues de travail 34,6 Mio. Mémoire libre avant
chaque palier : environ 3,0 Gio. **Non mesuré** : 1 million de lignes (non demandé, RAM locale limitée).
Le pic RSS à 500k (987 Mio, contre 698 Mio pour la publication L06) vient du chargement simultané de la
version active, du dépôt et de leur jointure : c'est l'entrée naturelle de L08 (lecture par blocs).
Première passe du benchmark (journal 132) : échec aux paliers 10k et 100k, qui a révélé D63 ; elle n'est
pas comptée comme mesure. Les mesures ont été prises avant le dernier ajustement de D63 (contrôle sous le
verrou restreint aux premières ventes, qui ajoute un calcul `groupby` sur la table active déjà chargée) :
non remesuré après cet ajustement.

## 20. GitHub et CI

- PR #19 : toujours **en brouillon**, ouverte, non fusionnée ; titre « Module 03 — Data engineering et
  ingestion (L00 à L07) » ; description mise à jour pour L07.
- CI sur `3146343` (exécution 50287510130) : **6/6 verts**. Détail : `test` (6 min 44 s),
  `windows-training`, `windows-import-worker-versions` 3.11 et 3.14, `windows-qa-script` et GitGuardian.
- Le commit de tête ne modifie que ce rapport. Sa CI est vérifiée avant la clôture et indiquée dans la
  description de la PR.
- `main` n'a pas changé (`0606f28`) ; checkout principal non modifié ; aucun déploiement, rien sur Vercel.

## 21. Limites et risques résiduels

- La mémoire du delta croît avec la taille de l'historique (table active entière + dépôt) : environ
  1 Gio à 500k lignes. Plafond à traiter en L08 (blocs, partitionnement par mois).
- La carte des premières ventes est lue avant le verrou, puis recalculée sous le verrou. Si une première
  vente a changé pendant la préparation, l'import est refusé (`plan_stale`) et doit être relancé : c'est
  sûr, et rare.
- Une correction « magasins entiers » retire les produits absents du fichier sur la période : l'interface
  l'annonce, mais rien n'est restauré automatiquement. Le retour arrière vers la version précédente reste
  possible.
- Devises : non modélisées (contrat) ; aucune conversion.
- Purge : reportée (D62) ; le volume grandit avec chaque version (environ 4,4 Mio par version à 500k
  lignes).
- Événements d'audit des réimports sans effet : un par dépôt. Ils sont bornés par dépôt, mais aucune
  rotation n'est prévue.
- Recette visuelle manuelle : non faite (facultative).

## 22. Recommandations pour L08

1. Delta et normalisation par blocs (par mois ou par partition de séries) pour borner la RAM.
2. Empreintes série × mois déjà disponibles : comparer d'abord les empreintes, puis ne charger que les
   mois qui diffèrent.
3. File d'imports par organisation (ING-17) ; garder les verrous par espace.
4. Décider Parquet ou CSV gzip pour les versions, en mesurant aussi la lecture de la version active.
5. Rotation bornée du journal d'audit ; puis étude d'une purge désactivée par défaut, testée sur données
   synthétiques, qui revérifie les références sous verrou.

## Verdict

**GO pour M03-L08**, sous réserve de l'autorisation explicite de l'utilisateur. L08 n'est pas commencé.

Justification :
- tous les objectifs de L07 sont démontrés par des tests verts, y compris le scénario H par HTTP
  (3 versions, pas de quatrième, correction conservée, empreintes hors oct.–déc. identiques) ;
- ING-06 est résolu par XPASS strict. Le registre des défauts connus est vide et il reste 0 xfail ;
- la suite donne 1227 réussis, 0 échec, 9 ignorés. Recettes : HTTP 100/100, Edge 59/59 sur le code
  final. CI : 6/6 sur le SHA du code ;
- aucune protection du module 02 n'a été affaiblie : CSRF, RBAC, isolation, et pas de contournement
  par simple confirmation.

Points ouverts, qui ne bloquent pas L08 et dont plusieurs en sont l'objet :
- environ 1 Gio de RSS à 500k lignes ;
- benchmark non remesuré après le dernier ajustement de D63 ;
- purge reportée ;
- devises non modélisées ;
- recette visuelle manuelle non faite.
