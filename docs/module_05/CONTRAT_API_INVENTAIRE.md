# Contrat de l'API d'inventaire — M05-L09-B

Version 1 (L09). Routes sous `/api/spaces/{space}/inventory/…`, implémentées dans `src/serve/inventory_api.py`
(présentation seulement) ; toute règle vit dans `src/inventory/` (`views.py`, `recommend.py`,
`decision_settings.py`, contrat `contract.py`). JSON strict (`null`, jamais `NaN`).

## 1. Protections (module 02, inchangées)

| Garantie | Mise en œuvre |
|---|---|
| Authentification | session + cookie ; 401 sinon |
| Organisation et espace | `workspace_or_403` / `ctx_or_404` : un espace d'une autre organisation répond **404** (jamais 403, aucune fuite d'existence) |
| Rôle par action | `read` : lecteur, analyste, administrateur ; `write`, `simulate`, `export` : analyste et administrateur |
| CSRF | jeton `X-CSRF-Token` exigé pour toute méthode non sûre (middleware) |
| Limites de corps | JSON 2 Mio ; dépôt de fichier : limite des dépôts (middleware) **et** 64 Mio lus en flux par la route |
| Verrous | réglages : verrou de publication de l'espace (409 `espace_occupe`) ; imports : `ImportTransaction` ; calcul : un seul par espace (409 `calcul_en_cours`) |
| Aucune commande transmissible | aucune route n'appelle un fournisseur ; l'export porte « pas un bon de commande » |

## 2. Routes

| Méthode et chemin | Droit | Rôle | Réponse |
|---|---|---|---|
| `GET inventory/summary` | read | indicateurs (valeur, périmètre, date, motif d'indisponibilité, filtre), niveaux A/B/C, qualité, état du jeu courant | 200 |
| `GET inventory/items?q&store&supplier&level&flag&sort&page&size` | read | liste paginée côté serveur (taille ≤ 200), facettes, filtres, tris | 200 ; 422 filtre ou tri inconnu |
| `GET inventory/items/{store}/{product}` | read | fiche : relevés réels, commandes, ventes récentes (56 j), recommandation, manques, péremption | 200 ; 404 |
| `GET inventory/suppliers` | read | faits datés par fournisseur, délais déclarés et observés (n < 5 = « effectif insuffisant ») ; aucune note | 200 |
| `GET inventory/readiness` | read | contrôles, motifs d'indisponibilité avec effectif, formulaire, action suivante | 200 |
| `GET inventory/schema` | read | contrat `horizon.inventory` et tables saisissables | 200 |
| `GET inventory/settings` | read | réglages, lecture métier, historique | 200 ; 409 illisibles |
| `PUT inventory/settings` | write | nouvelle révision (auteur, date) ; niveau de service imposé 0,90 | 200 ; 409 ; 422 |
| `POST inventory/imports/preview?kind=` | write | dépôt (CSV, Excel), aperçu, correspondance proposée ; **rien n'est publié** | 200 ; 413 ; 422 |
| `POST inventory/imports/publish` | write | validation complète du contrat, publication transactionnelle idempotente | 200 (`importe` / `deja_importe`) ; 404 ; 409 ; 422 |
| `GET inventory/imports` | read | lots (immuables) et journal (action, table, auteur, origine, statut) | 200 |
| `POST inventory/entries` | write | saisie d'une ligne du contrat ; date de connaissance = instant serveur | 200 ; 422 |
| `POST inventory/recommendations/compute` | write | calcul explicite d'un **jeu immuable** | 200 ; 409 ; 422 |
| `GET inventory/recommendations[?set_id]` | read | en-tête du jeu, état de péremption | 200 ; 404 |
| `POST inventory/recommendations/verify` | write | réutilisation comme décision actuelle : refusée si périmée ou empreinte différente | 200 ; 409 `recommandation_perimee` / `empreinte_differente` |
| `POST inventory/simulate` | simulate | scénario sur la projection du jeu courant ; **aucune écriture** ; `reference` nomme la base comparée (`sans_nouvelle_commande`, M06-L06) | 200 ; 404 ; 409 ; 422 |
| `GET inventory/export.csv?kind=recommandations\|inventaire` | export | CSV protégé contre les formules (`safe_cell`) | 200 ; 409 |

## 3. Ce que le client ne peut jamais imposer

Le serveur ignore ou refuse tout niveau, qualification, quantile, quantité retenue ou date de connaissance envoyés
par l'interface : `service_level` ≠ 0,90 → 422 ; `known_at` dans une saisie → 422 (`champ_inconnu`) ; le calcul ne
lit que les données publiées. Les seules valeurs libres sont les **hypothèses** du simulateur, publiées comme
telles et jamais enregistrées.

## 4. Valeurs inconnues

Une donnée absente est `null` accompagnée d'un motif (`unavailable`, `statut`, `status`) ; elle n'est jamais
remplacée par 0. Aucune somme de quantités entre produits (unités) ni de montants entre devises.

## 5. Recommandations

Voir `CONTRAT_RECOMMANDATIONS.md` (champs, empreintes, péremption, immutabilité).
C00 : le calcul répond 409 `entrees_modifiees` si une entrée change pendant le calcul, 409 `modele_illisible` si le
modèle en service est endommagé, 409 `configuration_illisible` ou `reglages_en_cours` ; rien n'est alors publié.

## 6. Caches

Index des pages par (organisation, espace, version des ventes, empreinte d'inventaire, jeu de recommandations),
16 entrées au plus, invalidé à chaque écriture ; jamais partagé entre organisations. La permission est vérifiée
avant toute lecture du cache. Aucun réentraînement ni calcul de recommandation à l'ouverture d'une page.

## 7. Ajouts L10 (28/12/2026)

| Méthode et chemin | Droit | Rôle | Réponse |
|---|---|---|---|
| `POST inventory/recommendations/compute` `{"background": true}` | write | calcul en tâche de fond ; un double clic renvoie la tâche en cours (`created: false`) | 202 ; 409 ; 422 |
| `GET inventory/recommendations/job` | read | état : `en_cours`, `termine`, `echec`, `annule`, `interrompu` ; étape, progression, `set_id` | 200 |
| `POST inventory/recommendations/job/cancel` | write | annulation entre deux étapes, avant toute écriture ; le jeu précédent reste courant | 200 |
| `GET inventory/journal?start&end&store&product&supplier&status&level&profile&page&size` | read | décisions (une par série et par jour), réponse, rapprochement | 200 |
| `GET inventory/journal/items/{store}/{product}` | read | chronologie des événements réels ; trace aucune consultation | 200 |
| `GET inventory/journal/metrics` | read | mesures avec population, effectif, dénominateur, exclusions, provenance | 200 |
| `GET inventory/journal/alerts` | read | alertes `alertes-1`, évaluations, « aucune action automatique » | 200 |
| `POST inventory/journal/feedback` | write | réponse ou correction (`corrects`), idempotente (`request_id`) | 201 ; 200 ; 404 ; 409 ; 422 |
| `POST inventory/journal/links` | write | rapprochement explicite décision ↔ ligne de commande | 201 ; 200 ; 404 ; 409 |
| `POST inventory/journal/links/cancel` | write | annulation d'un rapprochement (tracée) | 201 ; 404 ; 409 |

`GET inventory/items/{store}/{product}` trace une `consultation` (une par utilisateur, décision et jour ; un échec du
journal est signalé par `journal_warning`, jamais masqué). `GET inventory/summary` publie `priorities` (six règles
fixes, aucun score, un produit dans une seule catégorie, `actionable`) et `recommendations.known_after_decision`.
Contrat détaillé du suivi : `CONTRAT_SUIVI_DECISIONS.md`.

**Compatibilité `stock_90`** (D-M05-91) : le champ reste dans les réponses des prévisions pour les clients existants ;
`stock_90_meaning` précise `label` = « quantile 90 % des ventes sur 7 jours », `display` = `expert_seulement`,
`order_quantity` = `false`, `replaced_by` = `/api/spaces/{space}/inventory/recommendations`. Aucune interface ne l'affiche en mode simple.

## 8. Extensions de présentation M06-L05 (29/12/2026)

Ajouts **non scientifiques**, en lecture seule (D-M06-57) ; aucune route nouvelle, aucun seuil, aucun champ retiré.

| Route | Ajout | Sens |
|---|---|---|
| `GET inventory/items` | paramètres `state` (`a_traiter`, `declaree`, `sans_decision`), `seen` (`oui`, `non`), `fresh` (`inconnu`, `ancien`, `utilisable`) ; 422 si valeur inconnue | filtres sur toute la population, avant pagination |
| `GET inventory/items` | par ligne : `follow` (réponse déclarée au journal pour le jeu courant, `sans_reponse` ou `sans_decision`), `seen` (consultée par l'utilisateur courant), `stock_freshness` | consulter ≠ traiter ; `inconnu` ⇔ disponible inconnu ; `ancien` = motif `releve_trop_ancien` publié par le calcul |
| `GET inventory/items` | `population`, `states`, `fresh`, `order_note` | effectif avant filtres et règle d'ordre publiée (aucun score) |
| `GET inventory/items/{store}/{product}` | `opening` (jours d'ouverture déclarés, connus à la date de décision : `ouvert` / `ferme`), `stock_mode` (mode de rupture du jeu) | lecture des déclarations, jamais déduites des ventes |
| `GET inventory/suppliers` | par fournisseur : `references`, `references_missing_info`, `constraints_declared` ; `unassigned_references` | décomptes tirés de l'index ; aucune note de fournisseur |

L'index partagé (§6) ne reçoit jamais l'état d'un utilisateur (`follow`, `seen` ajoutés à la copie de la réponse).

**Cache des ventes récentes** (D-M06-59) : la fiche lit les ventes des 56 jours précédant la date de décision dans un
cache par (espace, version des données, empreinte de `pipeline.yaml` et `settings.yaml`, date), 4 entrées au plus,
vidé par `invalidate` ; valeurs identiques à la lecture directe. La liste le prépare en tâche de fond
(`HORIZON_INVENTORY_PREFETCH=0` le désactive). Aucun calcul de recommandation pour consulter une référence.
