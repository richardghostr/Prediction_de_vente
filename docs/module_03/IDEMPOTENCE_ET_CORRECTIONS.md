# Idempotence et corrections (M03-L07)

## 1. Quatre identités distinctes (D55)

| Identité | Calcul | Sert à |
|---|---|---|
| Fichier brut | SHA-256 des octets déposés (`raw/<aa>/<sha>`) | conserver l'original octet pour octet (L06) |
| Faits métier | empreinte canonique exacte de la table normalisée du dépôt (`deposit_facts_sha256`), indépendante de l'ordre des lignes et des colonnes | reconnaître un dépôt déjà vu |
| Version publiée | `dataset_version_id` = empreinte de l'identité de contenu (table publiée, découpage, granularité, contrat, choix d'import) | réutiliser une version identique |
| Événement d'import | `import_id` (manifeste d'import, ou événement `reimport_*` borné dans `audit.jsonl`) | tracer qui a déposé quoi, quand, avec quel résultat |

## 2. Table d'idempotence (preuves)

| Situation | Résultat | Test |
|---|---|---|
| Même fichier déposé deux fois | aucune version (`unchanged`) ; réglages, modèles, prévisions intacts ; événement d'audit | `l07_incremental::test_same_file_twice_renamed_or_reordered_creates_no_version` |
| Même fichier renommé | aucune version | idem ; `l06_versioning::test_BG_*` |
| Même contenu réordonné (lignes et colonnes) | aucune version | idem ; `l07_audit::test_finding_2_*` |
| CSV puis XLSX, mêmes faits et conventions | aucune version, aucun doublon | `l07_incremental::test_xlsx_and_csv_*`, `l07_api::test_csv_then_xlsx_*` |
| Même source, autre correspondance | réévaluée (delta), décision demandée si les faits diffèrent | `l07_incremental::test_same_source_with_another_mapping_or_policy_is_re_evaluated` |
| Même source, autre politique de qualité (jours absents) | réévaluation explicite : `policy_changed`, seul un remplacement confirmé | idem |
| Ancien fichier redéposé après une correction | `already_imported` : la correction n'est **pas** annulée, aucune version | `l07_incremental::test_company_h_scenario_*`, `l07_api::test_company_h_scenario_over_http` |
| Réimport après interruption | état entier (avant ou après), puis reprise sans doublon | `l07_incremental::test_interrupted_append_then_reimport_has_no_duplicates[1,4,9]` |
| Deux transactions identiques légitimes | multiplicité conservée (somme), réimport sans doublement | `l07_incremental::test_identical_legitimate_transactions_keep_their_multiplicity` |

Un réimport sans effet métier conserve la version active, la configuration, les exclusions, les réglages
de sélection, les modèles, entraînements, prévisions et rapports publiés. Aucun retour arrière implicite :
redéposer un ancien fichier dont les ventes ont été corrigées depuis ne restaure jamais l'ancien état
(seul le retour arrière confirmé de la page « Versions de vos données » le fait).

## 3. Corrections

- La portée est explicite et affichée : période (jours inclus), magasins, et `series_scope` :
  - `series` (défaut) : seules les séries présentes dans le fichier sont remplacées sur la période ;
  - `stores` : toutes les séries des magasins indiqués sur la période (les produits absents du fichier
    sont retirés ; l'interface le dit : « ils seront retirés »).
- Le dépôt doit tenir dans la portée (`deposit_outside_scope` sinon) ; après application, toute ligne hors
  portée est revérifiée identique (`outside_scope_modified` sinon, rien n'est publié).
- Un magasin absent d'un fichier de correction qui concerne un autre magasin n'est jamais touché
  (`test_correction_of_one_store_changes_nothing_else` : M1 intact, seules les séries-mois M2 d'oct.–déc.
  changent).
- Avant publication : plage, magasins et produits concernés, quantités avant/après par mois et par
  magasin × mois, jours ajoutés/remplacés/retirés (après), conséquences sur réglages et modèles.

## 4. Scénario H (obligatoire, par HTTP)

1. Import janvier–juin → version v1 (`initial`).
2. Ajout juillet–décembre → v2 (`append`), 24 séries-mois identiques, 24 nouvelles.
3. Correction octobre–décembre : 409 avec aperçu (octobre 496 → 744 sur la recette), puis correction
   confirmée sur le jeton → v3 ; 12 séries-mois modifiées, 36 identiques.
4. Ancienne source juillet–décembre renommée et réordonnée → `already_imported`.

Résultat : 3 versions, pas de quatrième, total = H1 + H2 + correction (calculé indépendamment), empreintes
mensuelles hors oct.–déc. identiques entre v2 et v3, lignée v1 → v2 → v3 sans cycle, retour arrière vers
v2 puis v3 exact, manifeste de v2 inchangé. Preuves : `l07_api::test_company_h_scenario_over_http`,
`l07_incremental::test_company_h_scenario_three_versions_and_correction_survives_old_reimport`, recette
HTTP (contrôles « L07 H1 » à « L07 H »), recette Edge (parcours L07).
