# Rapport M06-L08 — Données, imports unifiés, qualité, historique et première utilisation (01/01/2027)

Branche `feature/module-06-ux-ui`, PR brouillon #32. Base : L07 validé au SHA `d317d50` (CI 7/7). SHA final et CI :
§1 et description de la PR. Nature des preuves : **implémenté** (code), **testé** (commande et résultat), **observé**
(capture relue), **démontré sur fixture**, **non vérifié**. Aucune donnée réelle ni privée ; graines d'interface
6408 et 20261229 seulement ; aucune graine scientifique.

## 1. Commits et CI

| Commit | Objet |
|---|---|
| `694632b` | L08-A : unités et devises annoncées, horizons distingués, comparaisons partielles, accords |
| `b4afe56` | **L08-B (M03, commit distinct)** : UX-60, relecture exacte des mesures dans `delta.read_sales_csv` |
| `e836d35` | L08-G : formulaires d'inventaire en français métier, groupés |
| `8e74b47` | centre de données (`donnees-interface/1`), catalogue d'import, qualité, historique, modèles de fichiers, navigation |
| `d088c78` | qualité orientée résolution, conséquences après publication, onglets, contraste de légende, recettes |
| `1429689` | scénarios L08-A E fixés **avant** exécution |
| `8e5ab1a` | recettes HTTP, transversale et G, mesures, audit complet, documents (CI : 6/7, `ui-a11y` en échec, UX-73) |
| (final) | UX-73 : point de rupture du logo compact ; version des feuilles de style |

CI du SHA final : voir la description de la PR #32 (le lot n'est déclaré livré qu'une fois cette CI lue).

## 2. Consolidation de L07 (L08-A)

| Point | Résultat | Preuve |
|---|---|---|
| A unités et devises | « (unité non précisée) », « devise non précisée », jamais « ¤ » (D-M06-79) | testé (`test_m06_l08_presentation.py`) ; observé (captures 17, 18) |
| B horizons | `kind` évalué / mesure insuffisante / au-delà / non servi ; « horizon d'entraînement » (D-M06-80) | testé ; observé (19) |
| C historique faible (P6) | évolution publiée seulement si la période précédente est complète ; sinon écart à part (D-M06-81) | test d'intégration ; observé (20, 21) |
| D vocabulaire | accords des motifs à l'affichage, run jamais réécrit | testé (`fc_logic.test.mjs`) |
| E cas M04 réels | scénarios commités avant exécution (`SCENARIOS_L08_A_E.md`, `1429689`), aucun entraînement dédié ; lus sur 3 runs réels (ETS, ensemble, LightGBM). **E1 non observé** : aucun modèle en service ne lit les promotions, et l'interface ne dit jamais « prises en compte ». **E2 non observé** : aucune abstention sur ces runs (contrat couvert par les fixtures L07). **E3** : fourchette d'entreprise **non publiée** (« effectif d'étalonnage insuffisant »), motif affiché ; magasin : aucune fourchette recomposée | observé (`recette_g_l08.json`) |
| F Prévoir à 1 000 références | espace synthétique 125 × 8 × 150 jours (149 740 lignes), **un** entraînement réel (181 s, LightGBM retenu par M04 inchangé) ; premier affichage 390 ms ; fiche : médiane 130 ms, p95 233 ms ; vue d'ensemble côté serveur 276 ms ; JS d'ouverture 77,5 Kio gzip ; dérive sur 50 navigations : +0,7 Mio, 0 nœud, 0 écouteur | mesuré (`perf_mille_l08.json`) |
| G rejeu | double soumission d'entraînement : 202 puis 409 ; annulation : `cancelled`, modèle en service inchangé ; session révoquée : écriture et lecture 401 ; entraînement impossible : 409 explicite ; retour depuis une fiche de stock : contrôle a11y « retour à la file avec filtre conservé » OK | testé (`recette_g_l08.json` 8/8 ; audit a11y) |

## 3. UX-60 (L08-B)

Reproduit : 13,7 % des quantités et 13,3 % des prix relus différemment. Sur un pur ajout, l'assistant proposait une
décision (54 valeurs « changées ») au lieu d'un ajout. Correction isolée dans `src/ingestion/delta.py`
(`_exact_float` : validation par `to_numeric`, valeur par `astype("float64")`, garde-fou NaN/inf), commit M03
distinct `b4afe56`. Aucune version ancienne réécrite. `tests/unit/test_ux60_read_sales_exact.py` : 3 échecs sur
l'ancien lecteur, 8/8 après. Suite `tests/module03` + UX-60 + `test_import_http_security` : **1 019 réussis, 0 échec**
(886 s) ; rejouée en fin de lot avec tous les tests M06 : **1 153 réussis, 0 échec** (563 s, §10).

## 4. P-03, P-04, P-14, P-17

- **P-03 (importer)** : point d'entrée unique `data?tab=importer` (catalogue aux limites effectives : ventes 256 Mio,
  CSV/TXT/TSV/XLSX/XLSM/ZIP, plusieurs fichiers ; inventaire 64 Mio, une table par fichier, sans ZIP ; plan de
  promotions). Les chaînes M03 et M05 restent distinctes et annoncées comme telles. Assistant M03 : machine à états et
  5 écrans inchangés ; reprise, abandon, double soumission, étape sautée et publication sans confirmation testés (S04-S11, S20).
- **P-04 (qualité)** : problème → population → conséquence → correction → nouveau contrôle (réimport). Aucun score ;
  quarantaine téléchargeable, protégée contre les formules (S23) ; décisions M03 proposées puis décidées (S22a : la
  recette répond explicitement à la question « ventes nettes »).
- **Historique et versions** (rattaché par erreur à P-14 dans la première version de ce rapport ; correction L09,
  UX-80) : versions de ventes, sessions d'import et lots d'inventaire distingués ; comparaison descriptive (S16, S17) ;
  retour arrière = route M03 confirmée existante (S38), aucune restauration automatique ajoutée.
- **P-14 (saisir des relevés d'inventaire)** : formulaire groupé `stocks?tab=preparation&form=stock_snapshot` (L08-G).
  Parcours fiche produit → relevé pré-rempli → enregistrement → retour à la même fiche, sans nouveau calcul de
  recommandation, **vérifié en L09** (recette navigateur B19, `RAPPORT_L09.md` §2).
- **P-17 (compléter un fichier)** : STK-09 vérifié sur « Qté à commander », « QTÉ À COMMANDER », « Commande »,
  « Réassort », « Besoin », « Order », « Purchase », « À livrer »… (15 variantes, `test_m06_l08_fill_stk09.py`, 18/18) ;
  zéros initiaux et Unicode conservés ; produit inconnu jamais rempli par 0 ; formules neutralisées. Par HTTP : S36 et
  étape 16 de la recette transversale. `src/workspace/fill.py` n'est pas modifié.

## 5. Ventes et stocks

Formulaires d'inventaire (L08-G, prioritaire) : libellés métier et aides (`inv_fields.js`), groupes
Identification / Date et disponibilité / Mesure / Unité et devise / Provenance. Les codes M05 sont envoyés inchangés
(les 7 tables saisissables, toutes les natures de stock, statuts et types conservés) ; vide = inconnu, jamais 0 ;
unité jamais convertie ; retour à la fiche via `from`. Le type d'import est présélectionné (`kind`). Les trois modèles
d'inventaire ont été publiés par la chaîne M05 réelle (aperçu puis publication) ; republier le même fichier ne
duplique pas le lot (S29).

## 6. Historique

`historyPage` : carte des versions M03 (retour arrière confirmé), comparaison (`/data/compare`, égale à
`delta.compare`), sessions d'import avec leur état, lots d'inventaire (table, origine, lignes, rejetées). Les modèles
et leurs versions de données restent dans « Fiabilité des modèles ». Après publication, la carte « Ce que cette
publication change » (L08-J) dit ce qui est à jour et ce qui ne l'est pas (prévisions et stocks non recalculés
d'office, autorisation redemandée), avec des liens contextuels.

## 7. Catégories (L08-L)

**Non implémenté** (D-M06-90) : le concept est reconnu par le mapping M03 mais n'est pas publié dans les versions. Le
publier changerait le contenu, donc l'identité des versions. Contrat et proposition de lot :
`CONTRAT_INTERFACE_DONNEES.md` §4.

## 8. Préservation M03 / M04 / M05

- Tables protégées intactes hors exceptions autorisées : `test_m06_l07_perimeter.py` réussi ; seule exception M03 =
  `delta.py` (UX-60, commit distinct). `src/models`, `src/forecasting`, `src/inventory`, `src/evaluation`,
  `src/features`, `src/data`, `src/inference`, `src/workspace`, `src/security` : non modifiés.
- Aucune route d'écriture ajoutée : trois GET (`test_m06_l08_data_api.py`, empreinte de l'espace inchangée après lecture).
- Sécurité (§17) : 401 sans session, organisation étrangère 403/404, lecteur autorisé à lire, version inconnue 404,
  identifiant trop long 422, CSRF exigé (S35), quarantaine refusée hors rôle (S24), démo en lecture seule, exemples
  servis avec la CSP et `nosniff`. Plafonds d'import inchangés (lus, pas relevés). ING-16, ING-24, SEC-06 et SEC-07
  restent des réserves.
- M04 : aucun modèle, seuil ni réglage modifié ; les entraînements de recette sont ceux de la configuration par
  défaut. M05 : niveaux rapportés tels quels (8 références, toutes C, dans la recette transversale) ; aucun A forcé ;
  réglages jamais supposés (409 `reglages_absents` tant qu'ils ne sont pas déclarés). Verdicts M04 et M05 inchangés.

## 9. Parcours transversal (§19)

`tests/e2e/recette_transversale_m06_l08.py` : **17/17** (`recette_transversale_l08.json`). Espace neuf → première
utilisation → modèle de démonstration → dépôt, contrôle, publication confirmée → vue d'ensemble (autorisation non
donnée) → analyses → entraînement refusé sans autorisation → autorisation pour cette version → **entraînement réel
borné** (20 s, « ensemble ») → prévisions (horizon d'entraînement 7, 0 abstention) → 4 tables de stock par M05 →
calcul refusé sans réglages puis calculé après déclaration (8 références, niveau C) → fiche de stock → Compléter un
fichier (STK-09) → nouvelle version : autorisation redemandée, modèle signalé « version antérieure », historique conservé.

## 10. Tests

| Ensemble | Commande | Résultat |
|---|---|---|
| Front (node) | `node --test tests/web/*.test.mjs` | 104/104 |
| M06 ciblés + intégration | `pytest tests/unit/test_m06*.py tests/unit/test_ux60_read_sales_exact.py tests/integration/test_m06_l07_forecast_view.py tests/integration/test_web_api.py` | 130 réussis (avant les derniers ajouts) ; `test_m06_l08_data_api.py` 7/7, `test_m06_l08_fill_stk09.py` 18/18, `test_m06_l08_examples.py` 9/9 |
| `tests/module03` + M06 + UX-60 | `pytest -o addopts="" -q -rxX tests/module03 tests/unit/test_ux60_read_sales_exact.py tests/unit/test_m06_*.py tests/integration/test_m06_l07_forecast_view.py tests/integration/test_web_api.py` | **1 153 réussis, 0 échec, 0 xfail** (563 s), code final du lot |
| Lint bloquant | `flake8 … --select=E9,F63,F7,F82` | 0 |
| Recette HTTP (§18) | `tests/e2e/recette_m06_l08.py 8061 … --charge 10000,100000` | **42/42** (`recette_http_l08.json`) |
| Recette G + cas E | `tests/e2e/recette_m06_l08_g.py` | 8/8 |
| Recette transversale | ci-dessus | 17/17 |
| Captures | `tests/e2e/captures_m06_l08.mjs` | 21/21, 0 erreur JS |

Scénarios §18 couverts : 42 contrôles HTTP, 17 étapes transversales, 8 rejeux G, 21 captures navigateur et l'audit a11y.
La recette graphique manuelle n'a pas été réalisée (facultative).

## 11. Performances (§16, mesuré sur ce poste, instance QA)

| Mesure | Résultat |
|---|---|
| JS initial (gzip, hors graphiques) | 77,5 Kio (< 150) ; 124 Kio après les pages Données |
| Premier affichage Vue d'ensemble / Importer / Qualité / Historique | 124 / 124 / 129 / 124 ms (médianes, granularité 100 ms) |
| Lectures serveur | vue d'ensemble ≈ 80-96 ms ; catalogue ≈ 25 ms ; médianes toutes < 2 s (S39) |
| Import 10 000 lignes | dépôt et précontrôle 1,7 s ; contrôle 1,1 s ; publication 1,8 s |
| Import 100 000 lignes | dépôt et précontrôle 2,0 s ; contrôle 2,5 s ; publication 4,5 s ; pic du processus API 161 Mio (import dans son worker borné, non mesuré à part) |
| Inventaire (4 lignes) | aperçu 62 ms ; publication 122 ms |
| Mémoire navigateur, 40 navigations Données | +0,1 Mio, 0 nœud, 0 écouteur (après ramasse-miettes) |
| Prévoir à 1 000 références | §2 F |

## 12. Accessibilité (§20)

`a11y_m06_l04.mjs` étendu à `data?tab=apercu|importer|qualite|historique`, à la saisie d'inventaire groupée et, pour
l'espace vide, à la première utilisation et à l'assistant. Rapide : **24/24, 0 constat** (après correction d'UX-71) ;
négatif 13/13 ; complet : **24/24, 0 constat, 361 configurations** (`audit_l08_complet.json`, matrice §8). Essai avec un lecteur d'écran réel : non
réalisé (NVDA absent du poste, non installé).

## 13. Captures

`captures/l08/PLANCHE.md` : 21 captures (16 L08, 5 corrections L07), liens GitHub, relues.

## 14. Défauts et réserves

Résolus : UX-60, UX-66 à UX-73 (registre). Ouverts ou réservés : UX-59 (inchangé) ; catégories (D-M06-90, décision
M03) ; E1 et E2 non observés sur entraînement réel (aucun modèle lisant les promotions ni abstention sur ces jeux ;
rien n'a été forcé) ; E3 : fourchette d'agrégat non publiée sur ces jeux (effectif d'étalonnage) ; mémoire du worker
d'import non mesurée séparément ; lecteur d'écran réel ; recette graphique manuelle non réalisée. Réserves héritées
inchangées : ING-16, ING-24, SEC-06, SEC-07, verdict M04 (L11 NO GO), transfert M05 non démontré.

## 15. Recommandations pour L09

Observer E1/E2 sur un jeu où M04 retient un modèle à promotions (sans forcer) ; décider des catégories avec le
propriétaire de M03 ; mesurer la mémoire du worker d'import à 100 000 lignes ; poursuivre UX-59 ; essai NVDA si le
propriétaire l'autorise. L09 n'est pas commencé.
