# Rapport M06-L07 — Prévoir : prévisions, explicabilité, fiabilité (31/12/2026)

Branche `feature/module-06-ux-ui`, PR brouillon #32. Base : L06 validé au SHA `85e2719`. SHA final et CI : §1 et
description de la PR. Nature des preuves : **implémenté** (code), **testé** (commande et résultat), **observé**
(capture relue), **démontré sur fixture**, **non vérifié**.

## 1. Commits et CI

| Commit | Objet |
|---|---|
| `3fc3d9b` | L07-A : contrat d'analyse 1.1 (FIN-01), résidu prix-volume, finitions, UX-59 |
| `1c43d7d` | lectures de présentation `previsions-interface/1` (vue d'ensemble, fiche, émissions) |
| `58de6c7` | page Prévisions en six zones, graphique signature, UX-61 |
| `f9b7ced` | fiche produit, Fiabilité, Préparer les prévisions, Événements ; UX-62 |
| `5ecf909` | scénarios synthétiques Prévoir (graine d'interface 6407) ; repères des promotions |
| `4db2411` | sécurité des routes, recette HTTP, mesures, captures, documents |
| (suivant) | correctif : formulation STK-05 « étalonné en commun sur tous vos produits » rétablie dans `forecasts.js` |

CI de `4db2411` (run 53046215743) : 5/7. Échecs :

- `test` (Linux 3.11) : **régression réelle de L07**. `test_m05_l00_caracterisation::test_ui_no_longer_promises_nine_out_of_ten_per_product`
  (confinement STK-05) exige « étalonné en commun sur tous vos produits » dans `forecasts.js` ; la réécriture avait
  raccourci la mention en « étalonné en commun ». Formulation rétablie mot pour mot, assertion inchangée. Les tests
  M04/M05 qui lisent les textes de l'interface ont été rejoués en local (82 réussis).
- `windows-import-worker-versions (3.14)` : `test_m05_l11_transfert_runner` (« unité orpheline » non arrêtée en 30 s,
  puis verrou Windows). Aucun fichier exercé par ce test n'a changé en L07 (`src/inventory`, `src/workspace`, runner
  M05), et le job a réussi sur les 7 runs précédents de la PR. Il est classé comme **instabilité de délai, à
  surveiller**, mais pas comme démontré : il est rejoué par la CI du SHA final.

CI du SHA final : voir la description de la PR #32.

## 2. Consolidation L06 (L07-A)

- **FIN-01 résolu** (implémenté, testé) : une référence passée de 42 à « inconnu », ou de « inconnu » à 42, n'est plus
  une baisse ni une hausse ; classes `comparable`, `nouvelle`, `absente`, `reference_inconnue`, `actuelle_inconnue` ;
  classement sur les seules comparables ; `by_class` dont la somme égale la variation des totaux connus.
- Prix-volume : composante « non comparable », `residual_unattributable`, montants réconciliés (testé).
- Synthèse des analyses en phrases courtes ; filtres secondaires repliables sous 768 px ; « Stock actuel inconnu.; »
  corrigé à l'affichage (`tidyJoin`, texte M05 inchangé).
- **UX-59 partiel** (mesuré) : 6 248 → 4 799 ms à la première ouverture (10 000 références), réserve maintenue.
- UX-60 constaté (lecteur M03 à 1 ulp), non modifié.

## 3. Fonctionnalités de prévision (implémenté, observé)

- Univers Prévoir en quatre destinations ; « Préparer les prévisions » ajouté ; anciennes ancres conservées.
- Page Prévisions en six zones (captures 01-06, 11, 12, 18-20) : contexte compact (dates réelles, horizon et son
  statut, modèle actif, fraîcheur, version des données) ; synthèse ≤ 3 phrases ; indicateurs par unité et par devise ;
  graphique signature ; produits à examiner par motif ; tableau avec méthode, lignes sans prévision (jamais 0) et
  filtres méthode, variation, unité, devise, type de ventes, fiabilité ; contexte dans l'URL.
- Horizons 7/14/28/56 servis, 90 « non proposé » (la route accepte 56 jours au plus) ; statut lu dans le run.
- Graphique : observé plein, prévision en tirets depuis la dernière donnée, fourchette seulement publiée, zone
  « non évaluée » (dès l'origine si J+7 n'est pas qualifié), an dernier masquable, promotions déclarées, info-bulle avec
  date réelle et J+n, tableau équivalent. Vérifié à 320, 390, 768, 1 366, 1 920 px, clair et sombre.
- Fiche produit : dix questions (combien, avant, méthode, fiabilité mesurée, promotions lues ou non, an dernier,
  historique et dernière vente, observations, Z1, stock) ; fiche avec motif pour une série sans prévision ; liens
  Analyses et Stocks avec contexte ; aucune quantité à commander ; aucun entraînement (testé).

## 4. Explicabilité et fiabilité

- Fiabilité (captures 15, 16) : horizons mesurés avec motif ; suivi existant (réels initiaux et corrigés, source
  « émise » ou « rejouée ») ; journal des prévisions réellement émises (métadonnées, jamais recalculées) ; fiche
  explicative M04-L10 en mode simple et expert (importance ≠ cause, aucun SHAP local).
- Erreur affichée comme une erreur mesurée (période de test, J+1 à J+H, scénario sans plan) ; jamais une précision,
  une probabilité ni une garantie ; « indicatif » si l'horizon n'est pas qualifié.

## 5. Événements et simulations

- Événements à venir (captures 13, 14) : ce que le modèle actif lit, statut de chaque promotion déclarée (prise en
  compte, ignorée, inconnue), catalogue des capacités par modèle dérivé du registre, définitions des statuts.
- UX-62 corrigé : « prises en compte » exige une promotion dans l'historique.
- Simulation de la fiche : comparée à la prévision de référence, `plan_used` expliqué, retour à l'état initial.
- **Observé sur entraînement réel** : modèle ignorant les promotions (ETS retenu par le moteur, jeu L07).
  **Non observé** : modèle utilisant réellement des promotions apprises (le moteur ne l'a pas retenu ; rien n'a été forcé).

## 6. Parcours d'entraînement

« Préparer les prévisions » (capture 17) : état du modèle (aucun, actif, plus récent non activé, non activé), données
plus récentes que le modèle, autorisation liée à la version (inchangée, `trainWithConsent`), étapes réelles du serveur
sans pourcentage, carte de tâche existante (annulation, échec en français). Bouton non proposé à un rôle sans droit.
Échec, annulation, double soumission, révocation : comportements M01-M02 et M06-L01/L05 **inchangés et non rejoués en
L07** (contrats couverts par les suites existantes).

## 7. Continuité

Prévisions → fiche → Analyses des ventes (`products`, magasin) et Stocks (`tab=produits&p=`) ; Fiabilité ↔ Préparer ;
Événements → Prévisions ; bandeau de version antérieure des données. Retour depuis la fiche Stocks (scénario 38) :
mécanisme L05 inchangé, non rejoué.

## 8. Parité scientifique (testé)

`git diff 85e2719 -- src/models src/forecasting src/evaluation src/inventory src/features src/data src/inference
src/ingestion src/workspace src/security` : **vide**. `tests/integration/test_m06_l07_forecast_view.py` (7 tests) :
vue d'ensemble, tableau et fiche égaux à `base_forecast`, `forecast_table`, `series_detail` (à l'arrondi publié),
statuts d'horizon jamais étendus, aucun entraînement lancé par une lecture, catalogue conforme au registre.
Verdict M04 inchangé ; ML-45, ML-46, REEL-BIAIS, REEL-Z1 non concernés par les écrans modifiés ; transfert M05
toujours non démontré.

## 9. Sécurité (testé)

`tests/unit/test_m06_l07_forecast_api.py` : 401 sans session ; 403/404 pour une autre organisation, sans donnée
renvoyée ; lecteur autorisé à lire ; horizon 90 et `limit` 101 refusés (422) ; valeurs trop longues refusées ; codes
spéciaux (`<b>`, `|`, `../`, U+202E) sans erreur 500. Recette HTTP : autre organisation refusée (404). Aucune route
d'écriture ajoutée ; CSP inchangée (modules de même origine).

## 10. Performances (mesuré, `captures/l07/perf_navigateur_l07.json`)

| Mesure | Résultat | Cible |
|---|---|---|
| JS à l'ouverture (Synthèse), hors bibliothèque de graphiques | 17 modules, **76,8 Kio gzip** | ≤ 150 |
| JS après la page Prévisions | +3 modules (vue, `charts_fc.js`, `fc_logic.js`), 93,8 Kio | — |
| Page Prévisions, premier affichage (80 séries) | 627 ms | — |
| Fiche produit (10 fiches successives) | médiane **257 ms**, p95 **283 ms** | < 500 |
| Temps serveur vu du navigateur | overview 433 ms (froid), card 177-197 ms | — |
| 50 navigations dans Prévoir (10ᵉ → 50ᵉ) | tas +0,5 Mio, nœuds 0, écouteurs 0 | aucune fuite |

1 000 références : non remesuré en L07 (banc L06 inchangé pour Stocks) ; 10 000 : UX-59 (§2).

## 11. Tests et recettes

| Commande | Résultat |
|---|---|
| `node --test tests/web/*.test.mjs` | 92/92 |
| `pytest tests/unit/test_m06_l06_sales_analytics.py tests/unit/test_m06_l06_analytics_api.py tests/unit/test_m06_l07_perimeter.py` | 37 réussis |
| `pytest tests/integration/test_m06_l07_forecast_view.py` | 7 réussis |
| `pytest tests/unit/test_m06_l07_forecast_api.py` | 4 réussis |
| `python tests/e2e/recette_m06_l07.py` (services réels, QA) | **17/17** (`captures/l07/recette_m06_l07.json`) |
| `python tests/e2e/run_ui_audit.py --rapide` | 24/24 contrôles, 0 constat, négatif 13/13 |
| `python tests/e2e/run_ui_audit.py` (complet, toutes largeurs, zoom 200 et 400 %) | **24/24**, 0 constat, négatif 13/13, 370,9 s (`captures/l07/audit_l07_complet.json`) |
| `pytest` tests M04/M05 lisant les textes de l'interface (`test_api_ui`, `test_m04_*_ui/explain/defects/surveillance`, `test_m05_l00_caracterisation`, `test_m05_l10_*`) | 82 réussis |
| `pytest tests/unit/test_m06*.py tests/integration/test_m06_l07_forecast_view.py` | 82 réussis |
| `pytest test_web_api.py test_security_middleware.py` | 23 réussis |
| `flake8 … --select=E9,F63,F7,F82` | 0 |

Scénarios obligatoires (§17 de la mission) :

| Nature | Scénarios |
|---|---|
| Exécutés contre les services réels (recette HTTP ou captures) | 3, 4, 5, 8, 9, 10, 11, 15, 16, 18, 19, 21, 23, 25, 26, 28, 29, 31, 36, 37 |
| Tests de contrat (Python ou Node) | 1, 6, 12, 17 (unités jamais additionnées), 24 (abstention : fiche et tableau, logique testée), 27 (fourchette publiée seulement), 35 |
| Inchangés, couverts par les suites antérieures, non rejoués en L07 | 2, 7, 13, 14, 20, 30, 32, 33, 34, 38 |
| Non observés sur un entraînement réel | 22 (modèle utilisant réellement les promotions), 24 (abstention réelle) |

## 12. Captures

20 captures relues : `captures/l07/PLANCHE.md` (liens GitHub). Séquence vidéo commentée : non réalisée.

## 13. Limites et réserves

- Abstention et promotions réellement apprises non observées sur un entraînement réel.
- UX-59 (première ouverture à 10 000 références) et UX-60 (lecteur M03) ouverts.
- Aucune fourchette d'agrégat sur les jeux QA (effectif d'étalonnage insuffisant) : la fourchette tracée n'est vue
  que dans la logique testée et sur la fiche produit.
- Essai avec un lecteur d'écran réel non réalisé ; aucune conformité complète revendiquée.
- Validation esthétique finale : réservée au propriétaire. Recette graphique manuelle : non réalisée.

## 14. Recommandations pour L08

Unifier les imports ventes et stocks et « Compléter un fichier » ; noms de champs métier dans la préparation des
stocks ; un jeu synthétique où le moteur retient un modèle à promotions (sans rien forcer) pour observer le statut
« pris en compte » ; mesure 1 000 références de l'univers Prévoir ; décider du sort d'UX-60 avec le propriétaire de M03.
