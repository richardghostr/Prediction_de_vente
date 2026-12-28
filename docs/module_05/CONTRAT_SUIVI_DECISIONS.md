# Contrat — suivi des décisions de réapprovisionnement (M05-L10-E, STK-11)

État : livré en L10 (28/12/2026). Code : `src/inventory/journal.py` (journal), `src/inventory/followup.py`
(population, métriques, alertes), `src/inventory/views.py` (`journal_*`), `src/serve/inventory_api.py` (routes),
`src/inventory/journal_cli.py` (archivage). Tests : `tests/module05/test_m05_l10_journal.py` (19).

## 1. Ce qui est distingué (jamais confondu)

| Fait | Où | Créé par |
|---|---|---|
| Calcul d'un jeu de recommandations | événement `calcul` | `recommend.compute` (synchrone ou tâche de fond) |
| Publication comme jeu courant | événement `publication` | idem, si le jeu devient courant |
| Décision proposée | instantané `decisions/<set_id>.json`, une ligne par série | écrit **une seule fois** par jeu (contenu déterministe) |
| Consultation d'une fiche | événement `consultation` | une par utilisateur, décision et jour |
| Réponse de l'utilisateur | événement `retour` | `POST /journal/feedback` |
| Commande déclarée, réception | tables d'inventaire `purchase_order_line`, `receipt` | imports ou saisie, jamais le journal |
| Lien décision ↔ commande | événement `rapprochement` / `rapprochement_annule` | `POST /journal/links`, explicite |

« Suivie » signifie « je retiens la quantité proposée » : ce n'est **pas** une commande passée. Horizon ne transmet
rien à un fournisseur. Aucun apprentissage, réentraînement, changement de politique ou de seuil n'est déclenché par
le journal.

## 2. Décision figée

Champs (`journal._decision`) : `decision_id` (= SHA-256(`set_id|series_key`)[:20]), `set_id`, `computed_at`,
`decision_date`, `organization_id`, magasin, produit, fournisseur, unité, stock connu, commandes et réceptions connues,
prévision et protection (`forecast_protection`), politique et quantile, contraintes, quantités (`theoretical_need`,
`proposal`, pas, admissibles…), niveau, situation, motifs, qualification, profil (`chain.profile_classes`),
versions (données, run, inventaire, réglages, moteur), hypothèses, empreinte (`digest`). Jamais recalculée après coup :
une correction antidatée des données change la lecture du rapprochement, jamais la décision.

**Une décision par série et par jour.** Un recalcul du même jour produit un autre jeu (autres `decision_id`), mais la
population du suivi n'en retient qu'un : celui auquel l'utilisateur a répondu ou qu'il a rapproché, sinon le plus
récent ; les autres sont comptés (`recalculs_meme_jour`). Une réponse n'est jamais effacée par un recalcul (défaut
trouvé et corrigé par la recette L10-F, D-M05-99).

## 3. Réponses (`POST /api/spaces/{space}/inventory/journal/feedback`)

Statuts : `suivie`, `modifiee`, `refusee`, `reportee`, `commande_externe`. Motifs facultatifs : `tresorerie`, `place`,
`fournisseur`, `promotion`, `produit_retire`, `decision_commerciale`, `autre` ; commentaire ≤ 300 caractères.

| Cas | Réponse |
|---|---|
| statut ou motif inconnu | 422 |
| `modifiee` sans quantité | 422 `quantite_requise` |
| `refusee` / `reportee` avec quantité | 422 `quantite_sans_objet` |
| `suivie` sans quantité proposée (C, Z1…) | 409 `aucune_proposition` |
| `suivie` avec une quantité différente de la proposition | 422 `quantite_differente` |
| deuxième réponse sans `corrects` | 409 `retour_existant` |
| correction d'une réponse déjà corrigée | 409 `retour_deja_corrige` (corriger la plus récente) |
| même `request_id` (double clic) | 200, aucune écriture |
| autre organisation | 404 ; lecteur : 403 |

Une correction est une nouvelle ligne (`corrects` = réponse corrigée) : l'historique reste lisible.

## 4. Rapprochement (`POST /journal/links`, `/journal/links/cancel`)

Identifiants exacts de commande et de ligne, jamais devinés. 404 `commande_inconnue` ; 409 `commande_autre_article`,
`commande_anterieure` (commande datée avant la décision), `commande_deja_attribuee` (une ligne n'est attribuée qu'une
fois). État publié par décision : `rapprochee`, `rapprochement_propose` (un seul candidat dans la fenêtre : jusqu'à la
décision suivante, 14 jours au plus), `rapprochement_ambigu` (plusieurs), `aucune_commande_rapprochee`. Un candidat
n'est jamais rattaché d'office. Lignes rapprochées : `partielle`, `en_retard`, `unite_differente`, `annulee`.

## 5. Métriques (`GET /journal/metrics`)

Chaque mesure publie `value`, `evaluated`, `text` (motif si non évaluée), `unit`, `population`, `period`, `n`,
`denominator`, `exclusions`, `provenance`. Une vente n'est pas une demande ; aucune économie n'est annoncée sans
contrefactuel ; simulé ≠ observé ; les réponses décrivent les décisions du responsable, pas la qualité du moteur.
Surstock, gaspillage et couverture : **non évalués** (motif publié), jamais 0.

## 6. Alertes (`GET /journal/alerts`, règles `alertes-1`, figées avant toute mesure)

| Règle | Type | Condition |
|---|---|---|
| `rupture_observee` | incident opérationnel | dernier relevé final ≤ 0 daté de 7 jours au plus |
| `commande_en_retard` | incident opérationnel | ligne rapprochée attendue avant aujourd'hui, non reçue |
| `releve_ancien` | qualité des données | aucun relevé, ou relevé de plus de 7 jours |
| `refus_frequents` | information préventive | ≥ 8 réponses sur 56 jours ; part de refus ≥ 0,5 |
| `ruptures_frequentes` | alerte statistique | ≥ 20 cycles suivis observés ; binomiale exacte unilatérale, nominal 10 %, α = 1 % |

Sous l'effectif minimal : « Non évalué — historique insuffisant. ». Aucune alerte ne signifie pas une bonne
performance. Aucune action automatique.

## 7. Stockage, intégrité, archivage

`<espace>/inventory/journal/decisions/<set_id>.json` (écrit une fois) et `events/<AAAA-MM>.jsonl` (ajout seul, sous
verrou de processus, `fsync`, chaque ligne porte l'empreinte de la précédente). Ligne illisible (écriture
interrompue, disque plein) : comptée (`illisibles`), jamais interprétée ; l'ajout suivant repart sur une ligne neuve ;
ligne modifiée ou supprimée : `chaine_rompue`. Isolation : chaque enregistrement porte `organization_id`, filtré à la
lecture.

Archivage : `python -m src.inventory.journal_cli archive --space <slug> --before AAAA-MM-JJ [--execute]`.
**Simulation par défaut.** Mois clos seulement ; un zip par mois avec manifeste SHA-256, relu et vérifié avant le
retrait des fichiers libres ; seconde lecture différente → mois non archivé ; verrou pris → 409 `journal_occupe`.
Aucune purge. Restauration : décompresser le zip dans `inventory/journal/` (les lectures lisent aussi les archives).

Volume mesuré (banc L10, `performance.json`) : 2,17 ko par décision. Estimation annuelle (7 décisions par semaine et
par référence, 2 événements de 450 octets par décision, non compressé) : **≈ 112 Mo pour 100 références,
≈ 1,12 Go pour 1 000**. Hypothèse de cadence à confirmer en usage ; l'archivage mensuel compresse.

## 8. Interface

Onglet « Suivi des décisions » : filtres période / magasin / produit / fournisseur / statut / niveau (profil en mode
expert), mesures avec effectif, alertes et règles, tableau des décisions. Fiche produit : « Qu'avez-vous décidé ? »
(réponse, correction) et chronologie des **seuls événements réels** (décisions, réponses, rapprochements, commandes et
réceptions déclarées), jamais un historique reconstitué.
