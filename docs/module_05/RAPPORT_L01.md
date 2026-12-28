# M05-L01 — Rapport : contrat de données opérationnelles et confinement

**Autorisation** : propriétaire, 27/12/2026, qui valide L00 au SHA `8807536` et autorise L01 seulement.
**Branche** : `feature/module-05-inventory-optimization`, PR brouillon #31.

## 1. SHA

| Étape | SHA |
|---|---|
| Départ | `8807536` |
| Confinement (commit distinct) | `fe85fba` : CI verte (6/6, run 52037914251) |
| Contrat, temporalité, import | voir la PR #31 (dernier commit du lot) |

## 2. Confinement (partie A)

Il porte uniquement sur les textes, l'API et le remplissage de fichiers. Moteur M04 inchangé.

| Défaut | Ce qui change | État |
|---|---|---|
| STK-05 | Plus de « 9 fois sur 10 (mesuré) » par produit ni de « couvre la demande ». Libellé « Ventes hautes 7 j » : quantile nominal, étalonnage commun à tous les produits. La couverture affichée dans Fiabilité précise la population (tous produits), l'effectif (`n` semaines-produits), la période de contrôle et les exclusions (jours inconnus, ruptures). Elle n'est pas présentée comme un niveau de service | **confiné**, non résolu (L03) |
| STK-06 | Plus aucune consigne « commandez le stock conseillé ». API : `stock_90_meaning` (`order_quantity: false`, données non prises en compte) dans `/forecasts` et `/series` | **confiné**, non résolu (L04) |
| STK-09 | « Compléter votre fichier » ne remplit jamais une colonne de commande (« Qté à commander », « Commande », « Besoin », « Réassort », « Order », « Purchase »…). Il ajoute une colonne distincte « Prévision de ventes » avec un avertissement. Les vraies colonnes de prévision fonctionnent comme avant | **confiné**, non résolu (L09) |
| STK-10 | Conseils « commandez un peu moins » et « commander légèrement moins » remplacés par « tenez-en compte avant de décider de vos commandes ». Le motif d'alerte du suivi ne parle plus de « promesse » | **confiné**, non résolu (L09) |

Les tests de caractérisation STK-05 et STK-06 ont été inversés. Les verdicts de fiabilité (« Vous pouvez vous appuyer
sur ces prévisions pour vos commandes ») ont été gardés : ils ne donnent pas de quantité.

## 3. Contrat `horizon.inventory` (parties B et C)

Voir `CONTRAT_INVENTAIRE.md` et le code `src/inventory/`.

- **Tables** : 8 tables facultatives :
  - relevés de stock (6 mesures distinctes, jamais additionnées) ;
  - lignes de commande (restes, annulations, retards) ;
  - réceptions (partielles) ;
  - délais déclarés (les délais observés se calculent à partir des commandes et des réceptions) ;
  - contraintes ;
  - calendriers d'ouverture et de livraison distincts ;
  - coûts avec devise ;
  - péremption.
- **Provenance par ligne** : date d'effet, date de connaissance, source, lot (version), unité, statut de la valeur
  (connue, déclarée, inconnue ; « estimée » réservée au moteur), statut de validation.
- **Temporalité** (`temporal.py`). Les trois cas demandés sont testés :
  - une livraison prévue est connue dès la commande ;
  - une réception enregistrée plus tard n'est jamais connue rétroactivement ;
  - une correction antidatée ne réécrit pas l'état connu lors d'une décision passée.

  Le reste à recevoir est inconnu si l'annulation l'est, avec une borne haute. Le délai observé ne compte que les
  réceptions connues à la date de décision.

## 4. Intégration M03 (partie D)

- **Réutilisé** :
  - `ImportTransaction` (verrou de publication, journal, retour arrière) : un import interrompu ne publie rien
    (panne avant publication et panne pendant la bascule, testées) ;
  - la normalisation des noms et les niveaux en mots du mapping ;
  - la validation côté serveur ;
  - les diagnostics sans valeur brute.
- **Lots immuables** identifiés par empreinte : l'import est idempotent, les doublons techniques sont comptés, et
  un conflit à date de connaissance égale est rejeté.
- **Ancienne colonne de stock** : `non_qualifiee` par défaut. Aucun relevé n'en est tiré sans déclaration explicite.
  Les ruptures restent marquées pour l'apprentissage, comme avant.
- **Préservés** :
  - versions de ventes, modèles, `settings.yaml`, imports incrémentaux et isolation : aucun fichier existant n'est
    modifié, seul `inventory/` est ajouté au premier import ;
  - une entreprise qui n'importe que ses ventes ne voit aucun changement ;
  - routes, RBAC, CSRF, quotas et limites M02 : intacts, car aucune route n'est ajoutée.
- **Limites (D-M05-15, 17)** :
  - le vocabulaire de mapping d'inventaire est séparé du moteur M03, pour ne pas modifier les propositions sur les
    ventes ni le jeu figé ;
  - pas de mémoire apprise ;
  - le parcours d'import guidé (sessions HTTP, interface) n'est pas encore étendu à l'inventaire : il est prévu en
    L09, avec les protections M02.

## 5. Plan de validation (partie E)

`PLAN_VALIDATION.md` §3 bis ajoute :

- service par cycle et satisfaction des quantités, distingués ;
- ruptures partielles ;
- seuil minimal d'évaluabilité fixé avant la sélection, pour qu'une politique ne gagne pas en excluant les séries
  difficiles ;
- populations comparables ;
- aucune garantie de service non démontrée ;
- priorité stricte des motifs C ; une simulation B ne devient jamais une recommandation ;
- Online Retail II et Iowa limités à leurs parties de développement, sans stock ni délai inventés.

## 6. Tests (Windows, Python 3.14, venv unique)

Toutes les valeurs attendues sont calculées à la main dans les tests.

| Commande | Résultat |
|---|---|
| `pytest tests/module05` (caractérisation 9, confinement 11, contrat 25) | 45 réussis |
| `pytest tests/module05 tests/unit/test_fill.py tests/unit/test_import_atomicity.py tests/integration/test_plan_flow.py tests/integration/test_phase2_flow.py tests/module04/test_m04_l13_monitoring.py tests/module04/test_m04_cloture_surveillance.py tests/module04/test_m04_metier_ui.py tests/module04/test_m04_l02_protocol.py` | **150 réussis, 1 ignoré** (abstention prévue), 1 min 46 s |
| `flake8 src tests --select=E9,F63,F7,F82` | 0 |

Les suites M03 et M04 complètes sont déléguées à la CI.

Un défaut trouvé par les tests et corrigé : un lot entièrement en conflit avec un import antérieur était déclaré
« déjà importé » au lieu d'être refusé.

## 7. Ressources

Environ 5 minutes de calcul local (tests ciblés). Aucun Docker, aucun venv, aucune dépendance, aucun téléchargement.
Aucune donnée privée lue ; jeux finaux M04 et M05 intacts.

## 8. Limites

- Aucune projection de stock, aucune politique, aucune quantité à commander : prévues en L02-L05.
- Import d'inventaire par l'interface et par HTTP : prévu en L09.
- Ruptures partielles et intrajournalières : prévues en L02.
- Seuil de fraîcheur : fixé en L03.

## 9. Verdict

**GO pour L02** : le contrat, la temporalité, l'import transactionnel et le confinement sont livrés et testés.
L02 n'est **pas** commencé.
